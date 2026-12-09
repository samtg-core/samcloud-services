## 2026-12-09 — Obelisk's two Splash engines take 46 GiB each

- Each Obelisk Splash engine now starts with `--max-memory 46G`, and its queue reservation is 47,104 MiB instead of 61,440. This is step 2 of the tip-over plan (doc 1222 §6, task 1925). With two 60 GiB engines Obelisk had about 4.6 GB left, so vision (12,288 MiB) and image (18,432 MiB) ran on other hosts. At 46 GiB both tools can stay resident next to both engines.
- The deploy checks that each engine reports `context 160K` at start, that the second engine loads next to a full first one, and that first calls complete on both. To roll back, redeploy the previous commit's composition, or restore the run script recorded on task 1925 and restart.
