# GaugeBench Validation Report

- Dataset hash (`sha256`): `a5243ca892ded7060738e77adf4ff0afbda24daa1f571a5ec8bc6e988753fe4c`
- Total items: `600`
- Validation passed: `True`
- Solvability pass rate: `600/600`
- OCR pass rate (>=60% tick labels): `380/380` (mean recall `0.964`)
- CV Hough-line solver (difficulty<=2 linear): `67/76` (88.2%)

## Mutation Tests

- `t1_accept_ref`: `PASS`
- `t1_reject_off_by_one_tick`: `PASS`
- `t2_accept_ref`: `PASS`
- `t2_reject_wrong_ring`: `PASS`
- `t2_reject_wrong_unit`: `PASS`
- `t4_accept_ref`: `PASS`
- `t4_reject_wrong_letter`: `PASS`
- `t5_accept_ref`: `PASS`
- `t5_reject_swapped_digits`: `PASS`
- `image_mutant_ref_shift_exact`: `PASS`
- `image_mutant_angle_shift_exact`: `PASS`
- `image_mutant_mask_changed`: `PASS`

## Rejections & Regenerations

- `low_ocr_recall`: `11`

### Example Rejected Images
- `T1_0042` (ocr recall 0.29 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0042_ocr0.png`
- `T1_0043` (ocr recall 0.29 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0043_ocr0.png`
- `T1_0060` (ocr recall 0.22 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0060_ocr0.png`
- `T1_0060` (ocr recall 0.22 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0060_ocr1.png`
- `T1_0078` (ocr recall 0.29 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0078_ocr0.png`
- `T1_0093` (ocr recall 0.56 below 0.60): `D:\coding\2026\task2\samples\rejected\T1_0093_ocr0.png`
- `T2_0039` (ocr recall 0.25 below 0.60): `D:\coding\2026\task2\samples\rejected\T2_0039_ocr0.png`
- `T2_0040` (ocr recall 0.40 below 0.60): `D:\coding\2026\task2\samples\rejected\T2_0040_ocr0.png`
- `T6_0041` (ocr recall 0.22 below 0.60): `D:\coding\2026\task2\samples\rejected\T6_0041_ocr0.png`
- `T6_0072` (ocr recall 0.22 below 0.60): `D:\coding\2026\task2\samples\rejected\T6_0072_ocr0.png`

## Manual Fixes

- None
