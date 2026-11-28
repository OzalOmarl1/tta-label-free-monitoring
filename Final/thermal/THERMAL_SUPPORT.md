# Thermal Guard — Supported Features Report

**Machine:** Acer Nitro AN515-58 · Intel Core i5-12500H (12 cores / 16 threads) · NVIDIA GeForce RTX 4050 Laptop GPU (6 GB) · Windows 11 Pro · no administrator rights
**Script:** `Final/ttamon/thermal_guard.py` (in-process guard + standalone background monitor)
**Detection command:** `python -m ttamon.thermal_guard --probe`

| Feature | Status | Notes |
|---|---|---|
| GPU temperature | **Supported** | `nvidia-smi --query-gpu=temperature.gpu` (official NVIDIA tool) |
| GPU utilization | **Supported** | `nvidia-smi --query-gpu=utilization.gpu` (logged) |
| CPU temperature | **Partial (proxy)** | `psutil.sensors_temperatures()` is not available on Windows. The `Win32_PerfFormattedData_Counters_ThermalZoneInformation` counter (ACPI `\_TZ.TZ00`, tenths of a Kelvin), which needs no administrator rights, is read instead. This is the ACPI thermal zone temperature, not the core/package temperature; it updates at a resolution of roughly 5 s. |
| `MSAcpi_ThermalZoneTemperature` (WMI) | Not supported | "Access denied": requires administrator rights; it is tried and skipped on failure |
| GPU fan speed reading | Not supported | On the laptop GPU `nvidia-smi fan.speed` = `[N/A]` |
| Fan control | **Not used** | The operating system has no official fan control API (the vendor tool NitroSense offers no official programmatic interface). By rule, only the workload was throttled. |
| BIOS / firmware / voltage / clock speed / overclock | **Never changed** | The code contains no such calls |

## Policy
* Soft limits: **CPU 85 °C, GPU 80 °C**.
* `warn` zone (limit − 5 °C): 0.05 s sleep before every batch (duty-cycle).
* `hot` (limit reached): the workload is **fully paused**; it resumes once CPU ≤ 77 °C and GPU ≤ 72 °C (8 °C hysteresis).
* Batch size / worker reduction: `recommend_batch_size()` / `recommend_workers()` exist but are **not used in the TTA experiments**: the TTA result depends on the batch size, so this would change the experimental results. The batch size was also kept fixed during training (optimization protocol). Thermal events therefore only extend the run time and do not affect results.

## Observed behaviour (in this project)
Detailed CSV logs: `Final/results/logs/thermal_*.csv`; summaries in `thermal_collect_summary.json` and `train_curves_seed*.json` (`thermal` field).

| Workload | Pauses | Total pause time | Note |
|---|---|---|---|
| Source model training, seed 45 (GPU data pipeline) | 25 | 11.5 min | concurrent with prediction collection |
| Source model training, seed 46 | 9 | 3.7 min | |
| TTA prediction collection (all completed runs) | 30 | 12.9 min | `thermal_collect_summary.json` |
| Aborted training attempt with a CPU data pipeline | — | — | CPU kept reaching 85 °C; moved to the GPU (AUDIT) |

* The **GPU** never reached its 80 °C limit (observed peak **74.4 °C**); all throttling was caused by the CPU (ACPI zone).
* **CPU** observed peak: **90.1 °C** (ACPI zone). Cause: during the experiments the CPU temperature was read only once every 3 GPU readings (≈15 s), and within that interval the ACPI zone could overshoot the 85 °C threshold. The guard stopped the workload at every overshoot and resumed once CPU ≤ 77 °C. The default was later changed to `cpu_poll_every=1` (≈5 s).
* Thermal throttling does not affect the results: batch size, order and seeds are fixed; only the wall-clock time grows.
