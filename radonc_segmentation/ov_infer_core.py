# ============================================================
# ov_infer_core.py — общий движок скользящего окна для OpenVINO
# ------------------------------------------------------------
# Используется infer_ov.py (nnUNet-aligned преобработка — единственный
# вариант с 07.11; legacy удалён по вердикту на 10 кейсах).
#
# Что умеет:
#   - sliding window по (Z,Y,X) с гауссовым смешиванием перекрытий
#   - много-фолдовый ансамбль (накопление логитов, затем argmax)
#   - sync- и async-режим (AsyncInferQueue перекрывает преп/пост-
#     обработку с вычислением)
#   - накопление в np.memmap (32 класса × объём не влезает в 8 ГБ RAM)
#   - тайминги по фолдам и патчам
# ============================================================
import gc
import os
import queue as _queue
import shutil
import time

import numpy as np
import openvino as ov
from openvino.preprocess import PrePostProcessor
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

try:
    from numba import njit, prange
    _HAS_NUMBA = True
except Exception:
    # не только ImportError: numba может падать на чужих рантаймах
    # (например, старый coverage на Kaggle py3.13) — тихий numpy-фолбэк
    _HAS_NUMBA = False


def compute_gaussian_map(patch_size, sigma_scale=1 / 8):
    """Гауссова карта важности для смешивания перекрывающихся патчей (как в nnUNet)."""
    tmp = np.zeros(patch_size)
    center_coords = [i // 2 for i in patch_size]
    sigmas = [i * sigma_scale for i in patch_size]
    tmp[tuple(center_coords)] = 1
    gaussian_map = gaussian_filter(tmp, sigmas, 0, mode="constant", cval=0)
    return gaussian_map.astype(np.float32)


if _HAS_NUMBA:
    @njit(parallel=True, cache=True)
    def _argmax_weighted_numba(logits, w, inv_n):
        """argmax по классам с делением (l/w/inv_n); тай -> первый максимум (как np.argmax).
        Параллель по z, внутри c-внешний/(y,x)-внутренний обход — последовательная память.
        Арифметика деления идентична numpy-пути -> сегмент бит-в-бит (проверено, 06.11)."""
        nC, nZ, nY, nX = logits.shape
        out = np.empty((nZ, nY, nX), np.uint8)
        for z in prange(nZ):
            best = np.empty((nY, nX), np.float32)
            bi = np.empty((nY, nX), np.int32)
            for y in range(nY):
                for x in range(nX):
                    best[y, x] = logits[0, z, y, x] / w[z, y, x] / inv_n
                    bi[y, x] = 0
            for c in range(1, nC):
                for y in range(nY):
                    for x in range(nX):
                        v = logits[c, z, y, x] / w[z, y, x] / inv_n
                        if v > best[y, x]:
                            best[y, x] = v
                            bi[y, x] = c
            for y in range(nY):
                for x in range(nX):
                    out[z, y, x] = bi[y, x]
        return out

    @njit(cache=True, nogil=True)
    def _accumulate_f32_numba(accumulator, logits, gaussian, z_base, z0, y0, x0, channels_last):
        """Fused-накопление одним проходом: accumulator[..., voxel] += logits * gaussian.
        Заменяет multiply->acc_buf->add (−50% логического трафика, без acc_buf).
        channels_last: память logits (D,H,W,C) (выход NDHWC) — тогда внутренний
        цикл по c континуален. fastmath выключен: та же последовательность
        округлений (умножение, затем сложение) -> бит-в-бит с numpy-путём."""
        nC, nD, nH, nW = logits.shape
        nT = accumulator.shape[1]
        if channels_last:
            for z in range(nD):
                oz = z0 + z - z_base
                if oz < 0 or oz >= nT:
                    continue
                for y in range(nH):
                    oy = y0 + y
                    for x in range(nW):
                        g = gaussian[z, y, x]
                        ox = x0 + x
                        for c in range(nC):
                            accumulator[c, oz, oy, ox] += logits[c, z, y, x] * g
        else:
            for c in range(nC):
                for z in range(nD):
                    oz = z0 + z - z_base
                    if oz < 0 or oz >= nT:
                        continue
                    for y in range(nH):
                        oy = y0 + y
                        for x in range(nW):
                            accumulator[c, oz, oy, x0 + x] += logits[c, z, y, x] * gaussian[z, y, x]


    @njit(parallel=True, cache=True)
    def _argmax_raw_numba(logits):
        """argmax накопленных логитов БЕЗ нормализации: деление на положительную
        константу (W*N) класс не меняет. Тай -> первый максимум (strict >)."""
        nC, nZ, nY, nX = logits.shape
        out = np.empty((nZ, nY, nX), np.uint8)
        for z in prange(nZ):
            best = np.empty((nY, nX), np.float32)
            for y in range(nY):
                for x in range(nX):
                    best[y, x] = logits[0, z, y, x]
                    out[z, y, x] = 0
            for c in range(1, nC):
                for y in range(nY):
                    for x in range(nX):
                        v = logits[c, z, y, x]
                        if v > best[y, x]:
                            best[y, x] = v
                            out[z, y, x] = c
        return out


def _argmax_raw_numpy(logits, z_chunk=8):
    """NumPy raw argmax с ограниченными буферами (best+mask на чанк) —
    для машин без numba и для f16-аккумулятора (сравнения без конверсии)."""
    nC, nZ, nY, nX = logits.shape
    if nC > 256:
        raise ValueError(f"uint8-argmax поддерживает не более 256 классов, получено {nC}")
    seg = np.zeros((nZ, nY, nX), dtype=np.uint8)
    for z0 in range(0, nZ, z_chunk):
        z1 = min(z0 + z_chunk, nZ)
        best = np.array(logits[0, z0:z1], copy=True)
        mask = np.empty(best.shape, dtype=np.bool_)
        labels = seg[z0:z1]
        for c in range(1, nC):
            current = logits[c, z0:z1]
            np.greater(current, best, out=mask)
            np.copyto(best, current, where=mask)
            np.copyto(labels, np.uint8(c), where=mask)
    return seg


def compute_steps(shape, patch_size, stride_ratio):
    """Начала патчей по каждой оси; последний патч прижимается к краю (как в legacy)."""
    steps_list = []
    for i in range(3):
        d, p = shape[i], patch_size[i]
        if d < p:
            steps_list.append([0])
            continue
        step = max(1, int(p * stride_ratio))
        steps = list(range(0, d - p + 1, step))
        if not steps or steps[-1] + p < d:
            steps.append(d - p)
        steps_list.append(steps)
    return steps_list  # [z_steps, y_steps, x_steps]


def pad_to_patch(data, patch_size, pad_value=0.0):
    """Добивает объём до размера патча, если какая-то ось короче патча."""
    pad_needed = []
    for i in range(3):
        if data.shape[i] < patch_size[i]:
            pad = patch_size[i] - data.shape[i]
            pad_needed.append((pad // 2, pad - pad // 2))
        else:
            pad_needed.append((0, 0))
    if all(p == (0, 0) for p in pad_needed):
        return data, pad_needed
    data = np.pad(data, pad_needed, mode="constant", constant_values=pad_value)
    return data, pad_needed


def unpad(data, pad_needed):
    slices = tuple(
        slice(lo, data.shape[i] - hi) for i, (lo, hi) in enumerate(pad_needed)
    )
    return data[slices]


def body_bbox_zyx(data_zyx, threshold_hu=-300, margin=10):
    """Bounding box тела по HU в кадре (Z, Y, X). Возвращает (z0,z1,y0,y1,x0,x1) или None."""
    mask = data_zyx > threshold_hu
    if not mask.any():
        return None
    axes_ranges = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        present = np.any(mask, axis=other)
        idx = np.where(present)[0]
        lo = max(0, int(idx[0]) - margin)
        hi = min(data_zyx.shape[axis], int(idx[-1]) + 1 + margin)
        axes_ranges.append((lo, hi))
    z0, z1 = axes_ranges[0]
    y0, y1 = axes_ranges[1]
    x0, x1 = axes_ranges[2]
    return z0, z1, y0, y1, x0, x1


def crop_bbox(data_zyx, bbox):
    z0, z1, y0, y1, x0, x1 = bbox
    return data_zyx[z0:z1, y0:y1, x0:x1]


def uncrop_bbox(seg_zyx, original_shape, bbox):
    """Возвращает сегментацию в полный размер, вклеивая кроп в нулевое поле."""
    full = np.zeros(original_shape, dtype=seg_zyx.dtype)
    z0, z1, y0, y1, x0, x1 = bbox
    full[z0:z1, y0:y1, x0:x1] = seg_zyx
    return full


def probe_model(core, model_path, default_patch_size=(56, 192, 192)):
    """Читает модель и возвращает (model_ref, patch_size (Z,Y,X), num_classes).
    Вход может быть [N,C,Z,Y,X] или [C,Z,Y,X] — пространственные размеры всегда
    ПОСЛЕДНИЕ три измерения; статические берём из модели, динамические — из
    default_patch_size."""
    model = core.read_model(model_path)
    p_in = model.input(0).partial_shape
    if len(p_in) >= 3:
        spatial = list(p_in)[-3:]  # (Z, Y, X)
        patch_size = tuple(
            int(s.get_length()) if s.is_static else default_patch_size[i]
            for i, s in enumerate(spatial)
        )
    else:
        patch_size = tuple(default_patch_size)
    p_out = model.output(0).partial_shape
    num_classes = int(p_out[1].get_length()) if len(p_out) >= 2 and p_out[1].is_static else 32
    return model, patch_size, num_classes


def make_compile_config(num_threads, cache_dir, performance_hint=None, device="CPU"):
    """Конфиг компиляции OpenVINO. CPU-специфичные ключи добавляются только для CPU."""
    cfg = {}
    if str(device).lower().startswith("cpu"):
        cfg["INFERENCE_NUM_THREADS"] = str(num_threads)
    if performance_hint and str(performance_hint).upper() != "NONE":
        cfg["PERFORMANCE_HINT"] = str(performance_hint).upper()
    cfg["CACHE_DIR"] = cache_dir
    return cfg


def ensure_device(core, device):
    """Падаем с понятным сообщением, если устройство недоступно."""
    avail = core.available_devices
    base = str(device).upper().split(".")[0]
    if base not in [str(d).upper().split(".")[0] for d in avail]:
        raise SystemExit(
            f"Устройство {device!r} недоступно. OpenVINO видит устройства: {avail}\n"
            f"Если нужен gpu (Intel UHD 630): установите свежий драйвер Intel Graphics\n"
            f"с поддержкой OpenCL и проверьте: python check_devices.py"
        )


def _open_memmaps(tmp_dir, num_classes, shape, logits_dtype=np.float32, with_weights=True):
    # уникальные имена на процесс: два параллельных запуска с общим tmp_dir не конфликтуют
    suffix = f"_{os.getpid()}" if os.getpid() else ""
    logits_path = os.path.join(tmp_dir, f"ensemble_logits{suffix}.dat")
    weights_path = os.path.join(tmp_dir, f"ensemble_weights{suffix}.dat")
    logits_bytes = num_classes * int(np.prod(shape)) * np.dtype(logits_dtype).itemsize
    free = shutil.disk_usage(tmp_dir).free
    if free < logits_bytes * 1.1:
        raise RuntimeError(
            f"Недостаточно места на диске для временных файлов: нужно ~{logits_bytes / 1e9:.1f} ГБ, "
            f"свободно {free / 1e9:.1f} ГБ ({tmp_dir})"
        )
    logits_mm = np.memmap(logits_path, dtype=logits_dtype, mode="w+", shape=(num_classes,) + shape)
    t0 = time.perf_counter()
    logits_mm[:] = 0
    weights_mm = None
    if with_weights:
        weights_mm = np.memmap(weights_path, dtype=np.float32, mode="w+", shape=shape)
        weights_mm[:] = 0
    init_s = time.perf_counter() - t0
    print(f"   Обнуление аккумулятора ({logits_bytes / 2**20:.0f} МиБ): {init_s:.1f} с")
    return logits_mm, weights_mm, logits_path, weights_path


def _close_and_remove(mm, path):
    # Без mm.flush(): файл временный и сразу удаляется — принудительная
    # запись ~2 ГБ грязных страниц на диск перед удалением не нужна
    # (находка ревью 07.11; закрытие mapping отсоединяет файл, ОС
    # завершает запись фоново). Данные сегментации в файл не пишутся.
    try:
        mm._mmap.close()
    except Exception:
        pass
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def run_sliding_window(
    core,
    data_zyx,
    patch_size,
    stride_ratio,
    folds,
    *,
    model_base_path,
    model_filename,
    device,
    compile_config,
    tmp_dir,
    pad_value=0.0,
    n_async=1,
    accumulator="disk",
    batch_size=1,
    acc_precision="f32",
    sched="queue",
    output_layout="ncdhw",
    argmax_mode="weighted",
    streaming_z=False,
    log=print,
):
    """
    Основной прогон: пэддинг -> скользящее окно по фолдам -> argmax.
    data_zyx: нормализованный объём (Z, Y, X) float32.
    accumulator: "disk" (memmap-файлы) | "ram" (в ОЗУ; нужен запас ОЗУ:
    ~num_classes * объём * 4 байт, для медианного тома ~7 ГБ).
    batch_size > 1: модель пересобирается на динамический батч, патчи
    подаются пачками (эксперимент с THROUGHPUT-пропускной способностью).
    Возвращает (seg_zyx uint8 в кадре data_zyx, stats dict).
    """
    t_start = time.perf_counter()

    # patch_size и num_classes берём из модели первого фолда
    model0_path = os.path.join(model_base_path.format(folds[0]), model_filename)
    model_ref, patch_size, num_classes = probe_model(core, model0_path)
    del model_ref
    log(f"   Размер патча (Z,Y,X): {patch_size}, классов: {num_classes}")

    data_padded, pad_needed = pad_to_patch(data_zyx, patch_size, pad_value)
    if any(p != (0, 0) for p in pad_needed):
        log(f"   Объём добит до размера патча: {data_padded.shape}")

    steps_list = compute_steps(data_padded.shape, patch_size, stride_ratio)
    patch_indices = [
        (z, y, x) for z in steps_list[0] for y in steps_list[1] for x in steps_list[2]
    ]
    n_patches = len(patch_indices)
    log(f"   Патчей на фолд: {n_patches} (шаг {stride_ratio})")

    use_ram = str(accumulator).lower() == "ram"
    if not use_ram:
        os.makedirs(tmp_dir, exist_ok=True)
    logits_dtype = np.float16 if str(acc_precision).lower() == "f16" else np.float32
    if logits_dtype is np.float16:
        log("   Накопление логитов в fp16 (ACCUMULATOR_PRECISION=f16)")
    raw_argmax = str(argmax_mode).lower() == "raw"
    if raw_argmax:
        log("   ARGMAX_MODE=raw: веса не накапливаются, финализация без нормализации")
    logits_mm = weights_mm = None
    logits_path = weights_path = None
    fold_times = {}

    use_streaming = (streaming_z and len(folds) == 1 and logits_dtype is np.float32
                     and batch_size == 1 and _HAS_NUMBA)
    if use_streaming:
        slab_bytes = (num_classes * patch_size[0] * data_padded.shape[1]
                      * data_padded.shape[2] * 4)
        w_slab_bytes = (patch_size[0] * data_padded.shape[1] * data_padded.shape[2] * 4
                        if str(argmax_mode).lower() != "raw" else 0)
        need = int((slab_bytes + w_slab_bytes) * 1.5 + 700 * 2**20)
        avail = None
        try:
            import psutil
            avail = psutil.virtual_memory().available
        except Exception:
            pass
        if avail is None or avail < need:
            why = (f"нужно ~{(slab_bytes + w_slab_bytes) / 2**20:.0f} МиБ слэб "
                   f"(резерв x1.5 + 700 МиБ), доступно "
                   + (f"{avail / 2**30:.2f} ГБ" if avail is not None else "неизвестно (нет psutil)"))
            log(f"   STREAMING_Z отклонён: {why} — обычный аккумулятор")
            use_streaming = False
        else:
            log(f"   STREAMING_Z: слэб {(slab_bytes + w_slab_bytes) / 2**20:.0f} МиБ в ОЗУ, "
                f"memmap логитов не создаётся")

    try:
        if use_streaming:
            pass  # слэб выделяется внутри фолда; memmap логитов не существует
        elif use_ram:
            log("   Накопление логитов в ОЗУ (ACCUMULATOR=ram)")
            logits_mm = np.zeros((num_classes,) + data_padded.shape, dtype=logits_dtype)
            weights_mm = np.zeros(data_padded.shape, dtype=np.float32) if not raw_argmax else None
        else:
            logits_mm, weights_mm, logits_path, weights_path = _open_memmaps(
                tmp_dir, num_classes, data_padded.shape, logits_dtype=logits_dtype,
                with_weights=not raw_argmax
            )
        gaussian_map = compute_gaussian_map(patch_size)

        def to_cdhw(a):
            """Выход модели -> (C,D,H,W) (для батча (B,C,D,H,W)); раскладка определяется формой."""
            if a.ndim == 4:
                if a.shape[0] == num_classes:
                    return a
                if a.shape[-1] == num_classes:
                    return a.transpose(3, 0, 1, 2)
            elif a.ndim == 5:
                if a.shape[1] == num_classes:
                    return a
                if a.shape[-1] == num_classes:
                    return a.transpose(0, 4, 1, 2, 3)
            raise RuntimeError(f"Неожиданная форма выхода модели: {a.shape}")
        # Постоянный буфер взвешивания для numpy-фолбэка; при numba-пути не нужен
        acc_buf = None

        def accumulate(target, z_base, logits_c, z0, y0, x0):
            # logits_c: карта классов (C, Pz, Py, Px) для ОДНОГО патча (CDHW-логика;
            # память может быть CDHW или DHWC при OUTPUT_LAYOUT=ndhwc)
            nonlocal acc_buf
            z1 = z0 + patch_size[0]
            y1 = y0 + patch_size[1]
            x1 = x0 + patch_size[2]
            if _HAS_NUMBA and target.dtype == np.float32 and logits_c.dtype == np.float32:
                channels_last = logits_c.strides[0] == logits_c.itemsize
                _accumulate_f32_numba(target, logits_c, gaussian_map,
                                      z_base, z0, y0, x0, channels_last)
            else:
                if acc_buf is None:
                    acc_buf = np.empty((num_classes,) + tuple(patch_size), dtype=np.float32)
                # пересечение патча с окном target (в стриминге target — слэб
                # с относительными строками; возможно обрезание по краю)
                t_lo = max(z0, z_base)
                t_hi = min(z0 + patch_size[0], z_base + target.shape[1])
                src_lo, src_hi = t_lo - z0, t_hi - z0
                np.multiply(logits_c[:, src_lo:src_hi], gaussian_map[src_lo:src_hi],
                            out=acc_buf[:, :src_hi - src_lo])
                target[:, t_lo - z_base:t_hi - z_base, y0:y1, x0:x1] += acc_buf[:, :src_hi - src_lo]
            if weights_mm is not None:
                weights_mm[z0:z1, y0:y1, x0:x1] += gaussian_map

        for fold in folds:
            t_fold = time.perf_counter()
            model_path = os.path.join(model_base_path.format(fold), model_filename)
            log(f"   Фолд {fold}: загрузка {model_path}")
            model = core.read_model(model_path)
            if batch_size > 1:
                # динамический батч: переэкспорт модели не нужен
                pz, py, px = patch_size
                model.reshape({model.input(0).any_name:
                               ov.PartialShape(f"[1..{batch_size},1,{pz},{py},{px}]")})
            if str(output_layout).lower() == "ndhwc":
                # просим у плагина выход channels-last: последний conv уже отдаёт
                # acdeb (NDHWC), поэтому конверсия acdeb->abcde (~5% ядра) исчезает
                pp = PrePostProcessor(model)
                pp.output().tensor().set_layout(ov.Layout("NDHWC"))
                model = pp.build()
            compiled = core.compile_model(model, device, config=compile_config)
            infer_request = None  # создаётся только в sync-ветке (иначе лишний
            # запрос держит выходной буфер ~252 МиБ — находка ревью 07.11)
            in_name = compiled.input(0).any_name
            out_name = compiled.output(0).any_name

            # патчи группируются в пачки по batch_size
            batches = [patch_indices[i:i + batch_size]
                       for i in range(0, n_patches, batch_size)] if batch_size > 1 \
                else [[idx] for idx in patch_indices]

            pbar = tqdm(
                total=n_patches,
                desc=f"Фолд {fold}",
                unit="патч",
                ncols=100,
                bar_format="{l_bar}{bar:30}{r_bar}",
                dynamic_ncols=True,
            )
            done_count = 0

            def _extract(z0, y0, x0):
                return np.ascontiguousarray(
                    data_padded[z0:z0 + patch_size[0],
                                y0:y0 + patch_size[1],
                                x0:x0 + patch_size[2]]
                )

            def _run_rotate(batches_, acc_fn):
                """rotate-планировщик: ждём конкретный запрос, копим его результат
                и только потом переиспользуем слот — копия выхода не нужна,
                накопление перекрывается с инференсом остальных слотов.
                Вход пишем прямо в тензор запроса (np.copyto): ноль аллокаций
                и одна копия вместо двух на патч. acc_fn(logits_c, z0, y0, x0)."""
                rot_reqs = [compiled.create_infer_request() for _ in range(n_async)]
                in_bufs = [np.asarray(r.get_input_tensor(0).data) for r in rot_reqs]

                def _start(slot, batch_indices):
                    if len(batch_indices) == 1 and in_bufs[slot].shape == (1, 1) + tuple(patch_size):
                        z0, y0, x0 = batch_indices[0]
                        np.copyto(in_bufs[slot][0, 0],
                                  data_padded[z0:z0 + patch_size[0],
                                              y0:y0 + patch_size[1],
                                              x0:x0 + patch_size[2]])
                        rot_reqs[slot].start_async()
                    else:
                        # динамический батч или неожиданная форма входа — старый путь
                        if len(batch_indices) == 1:
                            z0, y0, x0 = batch_indices[0]
                            tensor = _extract(z0, y0, x0).reshape((1, 1) + patch_size)
                        else:
                            tensor = np.stack([_extract(*idx) for idx in batch_indices])[:, None]
                        rot_reqs[slot].start_async({in_name: tensor})

                def _collect(slot, batch_indices):
                    nonlocal done_count
                    rot_reqs[slot].wait()
                    c = to_cdhw(np.asarray(rot_reqs[slot].get_output_tensor(0).data))
                    for i, (z0, y0, x0) in enumerate(batch_indices):
                        acc_fn(c[i], z0, y0, x0)
                    done_count += len(batch_indices)
                    pbar.update(len(batch_indices))

                live = []
                for k, batch_indices in enumerate(batches_[:n_async]):
                    _start(k, batch_indices)
                    live.append((k, batch_indices))
                for batch_indices in batches_[n_async:]:
                    slot, done_ud = live.pop(0)
                    _collect(slot, done_ud)
                    _start(slot, batch_indices)
                    live.append((slot, batch_indices))
                while live:
                    slot, done_ud = live.pop(0)
                    _collect(slot, done_ud)

            if use_streaming:
                # Z-slab стриминг (один фолд): аккумулятор — активное окно по Z в ОЗУ;
                # завершившиеся слои аргмаксаются в seg, перекрытие сдвигается.
                # memmap-файл логитов не создаётся.
                pz_ = patch_size[0]
                seg = np.empty(data_padded.shape, dtype=np.uint8)
                slab = np.zeros((num_classes, pz_) + data_padded.shape[1:], dtype=np.float32)
                w_slab = (np.zeros((pz_,) + data_padded.shape[1:], dtype=np.float32)
                          if not raw_argmax else None)
                z_steps = steps_list[0]
                for gi, zk in enumerate(z_steps):
                    z_next = z_steps[gi + 1] if gi + 1 < len(z_steps) else data_padded.shape[0]
                    group_idx = [(zk, y, x) for y in steps_list[1] for x in steps_list[2]]
                    g_batches = [[idx] for idx in group_idx]
                    if w_slab is not None:
                        def acc_g(lg, zz0, yy0, xx0, _t=slab, _zb=zk, _w=w_slab):
                            accumulate(_t, _zb, lg, zz0, yy0, xx0)
                            _w[zz0 - _zb:zz0 - _zb + patch_size[0],
                               yy0:yy0 + patch_size[1],
                               xx0:xx0 + patch_size[2]] += gaussian_map
                    else:
                        def acc_g(lg, zz0, yy0, xx0, _t=slab, _zb=zk):
                            accumulate(_t, _zb, lg, zz0, yy0, xx0)
                    _run_rotate(g_batches, acc_g)
                    keep_n = z_next - zk
                    if w_slab is not None:
                        seg[zk:z_next] = _argmax_weighted_numba(
                            slab[:, :keep_n], w_slab[:keep_n], np.float32(1.0))[:keep_n]
                    else:
                        seg[zk:z_next] = _argmax_raw_numba(slab[:, :keep_n])[:keep_n]
                    if gi + 1 < len(z_steps):
                        keep = pz_ - keep_n
                        slab[:, :keep] = slab[:, keep_n:pz_]  # сдвиг по оси Z (ось 1)
                        slab[:, keep:pz_] = 0
                        if w_slab is not None:
                            w_slab[:keep] = w_slab[keep_n:pz_]
                            w_slab[keep:pz_] = 0
                log("   Финализация: выполнена потоково по слэбам (STREAMING_Z)")
            elif n_async > 1 and str(sched).lower() == "rotate":
                _run_rotate(batches,
                            lambda lg, zz0, yy0, xx0: accumulate(logits_mm, 0, lg, zz0, yy0, xx0))
            elif n_async > 1:
                done_q: _queue.Queue = _queue.Queue()

                def _cb(infer_request, userdata):
                    # Копируем выход, пока запрос не переиспользован
                    out = infer_request.get_output_tensor(0).data
                    done_q.put((userdata, np.array(out, copy=True)))

                async_q = ov.AsyncInferQueue(compiled, n_async)
                async_q.set_callback(_cb)

                for batch_indices in batches:
                    if len(batch_indices) == 1:
                        z0, y0, x0 = batch_indices[0]
                        tensor = _extract(z0, y0, x0).reshape((1, 1) + patch_size)
                    else:
                        tensor = np.stack([_extract(*idx) for idx in batch_indices])[:, None]
                    # start_async блокируется, пока нет свободного запроса —
                    # естественный backpressure, очередь результатов не растёт
                    async_q.start_async({in_name: tensor}, userdata=tuple(batch_indices))
                    # Разбираем готовые результаты, пока основной поток готовился к следующей пачке
                    while done_q.qsize() >= n_async:
                        batch_ud, logits = done_q.get()
                        c = to_cdhw(logits)
                        for i, (z0, y0, x0) in enumerate(batch_ud):
                            accumulate(logits_mm, 0, c[i], z0, y0, x0)
                        done_count += len(batch_ud)
                        pbar.update(len(batch_ud))
                async_q.wait_all()
                while not done_q.empty():
                    batch_ud, logits = done_q.get()
                    c = to_cdhw(logits)
                    for i, (z0, y0, x0) in enumerate(batch_ud):
                        accumulate(logits_mm, 0, c[i], z0, y0, x0)
                    done_count += len(batch_ud)
                    pbar.update(len(batch_ud))
                del async_q
            else:
                infer_request = compiled.create_infer_request()
                for batch_indices in batches:
                    if len(batch_indices) == 1:
                        z0, y0, x0 = batch_indices[0]
                        tensor = _extract(z0, y0, x0).reshape((1, 1) + patch_size)
                    else:
                        tensor = np.stack([_extract(*idx) for idx in batch_indices])[:, None]
                    result = infer_request.infer(inputs={in_name: tensor})
                    logits = to_cdhw(result[out_name])
                    for i, (z0, y0, x0) in enumerate(batch_indices):
                        accumulate(logits_mm, 0, logits[i], z0, y0, x0)
                    done_count += len(batch_indices)
                    pbar.update(len(batch_indices))

            pbar.close()
            if done_count != n_patches:
                raise RuntimeError(f"Фолд {fold}: обработано {done_count}/{n_patches} патчей")

            fold_times[fold] = time.perf_counter() - t_fold
            log(f"   Фолд {fold} готов за {fold_times[fold]:.1f} с "
                f"({fold_times[fold] / n_patches:.2f} с/патч)")
            del model, compiled, infer_request
            gc.collect()

        # --- Финализация (для STREAMING_Z уже выполнена по слэбам) ---
        if use_streaming:
            total_s = time.perf_counter() - t_start
            stats = {
                "n_patches_per_fold": n_patches,
                "folds": list(folds),
                "patch_size": tuple(int(p) for p in patch_size),
                "num_classes": num_classes,
                "fold_times_s": fold_times,
                "total_s": total_s,
                "sec_per_patch": sum(fold_times.values()) / max(1, n_patches * len(folds)),
                "shape_zyx": list(data_zyx.shape),
                "padded": any(p != (0, 0) for p in pad_needed),
                "batch_size": int(batch_size),
                "argmax_mode": str(argmax_mode),
                "streaming_z": True,
            }
            seg = unpad(seg, pad_needed)  # баг ревью 20.12: seg возвращался паддированным
            return seg, stats
        # --- Финализация (однопроходная): деление на веса и усреднение фолдов
        # делаем в чанке argmax-цикла, а не in-place во всём логит-хранилище —
        # экономит запись и перечтение аккумулятора (~4 ГБ трафика); арифметика
        # на элемент та же -> бит-в-бит. При numba — параллельный ядро-argmax
        # (x13 быстрее numpy на синтетике 06.11, тай-ы идентичны).
        t_fin = time.perf_counter()
        n_folds = len(folds)
        seg = None
        if raw_argmax:
            log("   Финализация: raw argmax (без нормализации)")
            if _HAS_NUMBA and logits_dtype is np.float32:
                seg = _argmax_raw_numba(logits_mm)
            else:
                seg = _argmax_raw_numpy(logits_mm)
        else:
            log("   Нормировка по гауссовым весам и усреднение фолдов...")
            weights_full = np.array(weights_mm, dtype=np.float32)  # (Z,Y,X) в ОЗУ
            safe_weights = np.where(weights_full > 1e-8, weights_full, 1.0)
            del weights_full
            seg = np.empty(data_padded.shape, dtype=np.uint8)
            if _HAS_NUMBA and logits_dtype is np.float32:
                # numba не поддерживает f16-арифметику: f16-аккумулятор уходит в numpy-путь
                log("   Финализация: numba-argmax (параллельный)")
                seg[:] = _argmax_weighted_numba(logits_mm, safe_weights, np.float32(n_folds))
            else:
                z_chunk = 16
                for z0 in range(0, data_padded.shape[0], z_chunk):
                    z1 = min(z0 + z_chunk, data_padded.shape[0])
                    block = np.array(logits_mm[:, z0:z1])  # копия чанка в ОЗУ (нативный dtype)
                    block /= safe_weights[z0:z1]
                    block /= n_folds
                    seg[z0:z1] = np.argmax(block.astype(np.float32), axis=0).astype(np.uint8)
                    del block
        log(f"   Финализация: {time.perf_counter() - t_fin:.1f} с")

        seg = unpad(seg, pad_needed)
        total_s = time.perf_counter() - t_start
        stats = {
            "n_patches_per_fold": n_patches,
            "folds": list(folds),
            "patch_size": tuple(int(p) for p in patch_size),
            "num_classes": num_classes,
            "fold_times_s": fold_times,
            "total_s": total_s,
            "sec_per_patch": sum(fold_times.values()) / max(1, n_patches * len(folds)),
            "shape_zyx": list(data_zyx.shape),
            "padded": any(p != (0, 0) for p in pad_needed),
            "batch_size": int(batch_size),
            "argmax_mode": str(argmax_mode),
        }
        return seg, stats

    finally:
        gc.collect()
        if logits_mm is not None:
            if logits_path is not None:
                _close_and_remove(logits_mm, logits_path)
            else:
                del logits_mm
        if weights_mm is not None:
            if weights_path is not None:
                _close_and_remove(weights_mm, weights_path)
            else:
                del weights_mm
        # пустую временную папку тоже убираем (если не пользовательская)
        try:
            if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
                os.rmdir(tmp_dir)
        except OSError:
            pass
        gc.collect()
