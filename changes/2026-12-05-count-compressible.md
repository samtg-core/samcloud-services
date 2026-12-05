## 2026-12-05 — Metal hosts count memory macOS can compress

- Task 1842; Sam, 5 Dec 03:34 UTC: "yes to count compressed". The cold-fit
  check on Slice read 35.6 GB usable. It counted free, inactive and
  speculative pages plus clean file cache, but not the roughly 17–22 GB of
  agent sessions and VM memory that macOS compresses. Qwen 4 Q4 then ran at
  524K with a 41 GB footprint and no swap growth.
- `_collect_metal` now adds what compression would free: anonymous memory,
  less accelerator in-use, times (1 − 1/ratio). The ratio is the
  compressor's own stored/occupied figure, capped at 2. The recorded Slice
  reading goes from 35,607 MB to 45,789 MB, and a 41 GB load fits.
- No credit is given unless `kern.memorystatus_vm_pressure_level` reads 1
  (normal), or when the compressor counters are missing. As before, the
  credit can only raise the old sum, and a resident model's weights are
  never counted.
