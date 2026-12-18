## 2026-12-18 — Record the device reading when a resident model crosses its budget

- Gateway INFO logs record aggregate accelerator use, the budget used for comparison and the model's lease coverage in MiB. Look for `Resident budget exceeded` and `Resident budget within`. A repeated reading on the same side of the threshold stays quiet.
- The comparison includes other device users. It cannot assign excess to an individual process. Admission and lease policy are unchanged.
