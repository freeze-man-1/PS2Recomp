# VU1 microprograms — Spectral Force Chronicle (SLPM-65967)

VU1 programs are dispatched by (program hash, start PC). Hash = FNV-1a 64 of the uploaded code.
All 89 programs in the ELF are native C++; only an unknown image would be interpreted, and that is logged.

- Table and wrappers: `src/lib/vu/ps2_vu1_dispatch.cpp`. Ports: `src/lib/vu/programs/`.
- `PS2X_VU1_LOG=1` logs uploads and entry points and dumps each distinct micro-memory image.
- `PS2X_VU1_VERIFY=1` runs native and interpreter on the same input and compares VU registers,
  flags, cycle count, data memory and PATH1 packets. The interpreter's result is the one used.
- `PS2X_VU1_INTERP=all` or `PS2X_VU1_INTERP=<name>,...` falls back to the interpreter.

## Seen at runtime (boot to title screen, 150 s run)

| Name | Upload | Bytes | Hash | Entry | Native | Runs / VU cycles each |
|---|---|---|---|---|---|---|
| `sprite_triangles` | one MPG, to 0x0000, before the first VU1 run; uploaded once | 376 | `b8208de1e1872327` | MSCAL 0x0000 | yes | 1,220,000+ / 113 (ITOP=2) |

No MSCNT, no other start address and no other upload was seen. Other screens (battle, menus) were
not exercised; run them with `PS2X_VU1_LOG=1` to extend this table.

`sprite_triangles` covers ITOP <= 64; larger counts use the interpreter. A malformed PATH1 packet
stops the program with the interpreter's error report, but not at the same PC.

## Title-screen speed

Vsync ticks per second over the last 45 s of a 140 s run, sdl3 + GPU GS, profiler on, machine quiet.

| Build | ticks/s |
|---|---|
| Interpreter, as before | 19.35, 19.98 |
| Interpreter without the 64 KB XGKICK buffer clears | 22.34 (one run) |
| `sprite_triangles` native | 31.04, 30.54 |

Verify: 1,140,000 in-game runs and 500,000 fuzz runs with special float values, 0 mismatches.

## All programs

`tools/vu1/scan_mpg.py` finds 89 programs in the ELF. `tools/vu1/lift_all.py <elf> <out>` writes one
`vu1_<name>.cpp` each. How each name is known: `tools/vu1/program_names.py`. There is no VU0 microcode.

Check: `ps2x_vu1check <images> <rounds> <recording>` (images from `tools/vu1/extract_mpg.py`) runs native and
interpreter on the same inputs and compares registers, flags, memory and kicked packets. Run it with
`PS2X_VU1_INTERP=sprite_triangles` so that im2dTriangle is checked too. Inputs are recordings from a battle
(5 programs), the same recordings adapted to the other programs of the family, and random values. Discarded
as invalid: endless runs, malformed packets, packets longer than VU1 memory.
"Reached" is the share of instructions seen in the 1 in 8 runs that were traced, so it is a lower bound;
instructions never reached are translated by the same rules but not compared.

| # | Name | Pairs | Compared | Different | Reached |
|---|---|---|---|---|---|
| 0 | `ptankVertsPartialFog` | 131 | 2076 | 0 | 100% |
| 1 | `ptankVertsPartial` | 117 | 2076 | 0 | 100% |
| 2 | `ptankVertsFog` | 121 | 1622 | 0 | 100% |
| 3 | `ptankVerts` | 106 | 1622 | 0 | 100% |
| 4 | `ptankPointsPartialFog` | 333 | 2048 | 0 | 99% |
| 5 | `ptankPointsPartial` | 274 | 2057 | 0 | 99% |
| 6 | `ptankPointsFog` | 311 | 1580 | 0 | 100% |
| 7 | `ptankPoints` | 263 | 1579 | 0 | 100% |
| 8 | `im2dLineFog` | 62 | 2400 | 0 | 96% |
| 9 | `im2dTriangleFog` | 76 | 2400 | 0 | 97% |
| 10 | `im2dLine` | 41 | 2400 | 0 | 95% |
| 11 | `im2dTriangle` | 47 | 2400 | 0 | 95% |
| 12 | `nullStub` | 4 | 3000 | 0 | 100% |
| 13 | `ptankQuadRot` | 193 | 1695 | 0 | 100% |
| 14 | `ptankQuadRotVtxColor` | 199 | 1692 | 0 | 100% |
| 15 | `ptankQuadRotVtxUv` | 193 | 2052 | 0 | 100% |
| 16 | `ptankQuadRotVtxColorUv` | 199 | 1692 | 0 | 100% |
| 17 | `ptankQuadPlat20` | 113 | 2052 | 0 | 100% |
| 18 | `ptankQuad` | 98 | 2052 | 0 | 100% |
| 19 | `ptankQuadVtxColor` | 112 | 2052 | 0 | 100% |
| 20 | `ptankQuadVtxUv` | 110 | 1695 | 0 | 100% |
| 21 | `ptankQuadVtxColorUv` | 113 | 1692 | 0 | 100% |
| 22 | `plainIsoCull` | 1487 | 2114 | 0 | 26% |
| 23 | `plainPerspCull` | 1839 | 2123 | 0 | 42% |
| 24 | `plainIsoLine` | 845 | 2400 | 0 | 42% |
| 25 | `plainPerspLine` | 933 | 2394 | 0 | 51% |
| 26 | `plainIso` | 1348 | 2400 | 0 | 30% |
| 27 | `plainPersp` | 1367 | 2397 | 0 | 37% |
| 28 | `bumpPersp` | 1406 | 2398 | 0 | 41% |
| 29 | `bumpIso` | 1337 | 2400 | 0 | 33% |
| 30 | `bumpPerspCull` | 1903 | 2112 | 0 | 35% |
| 31 | `bumpIsoCull` | 1550 | 2154 | 0 | 30% |
| 32 | `envPersp` | 1390 | 2400 | 0 | 41% |
| 33 | `envIso` | 1320 | 2400 | 0 | 32% |
| 34 | `envPerspCull` | 1882 | 2078 | 0 | 45% |
| 35 | `envIsoCull` | 1534 | 2085 | 0 | 29% |
| 36 | `bumpEnvPersp` | 1447 | 2399 | 0 | 43% |
| 37 | `bumpEnvIso` | 1378 | 2400 | 0 | 35% |
| 38 | `bumpEnvPerspCull` | 1944 | 2147 | 0 | 39% |
| 39 | `bumpEnvIsoCull` | 1591 | 2090 | 0 | 31% |
| 40 | `dualPersp` | 1340 | 2395 | 0 | 41% |
| 41 | `dualIso` | 1271 | 2400 | 0 | 33% |
| 42 | `dualPerspCull` | 1837 | 2156 | 0 | 35% |
| 43 | `dualIsoCull` | 1484 | 2067 | 0 | 29% |
| 44 | `skinIsoCull` | 1577 | 2045 | 0 | 36% |
| 45 | `skinPerspCull` | 1929 | 2046 | 0 | 50% |
| 46 | `skinIsoLine` | 935 | 2052 | 0 | 50% |
| 47 | `skinPerspLine` | 1023 | 2052 | 0 | 41% |
| 48 | `skinIso` | 1438 | 2052 | 0 | 28% |
| 49 | `skinPersp` | 1457 | 2052 | 0 | 50% |
| 50 | `skinBumpPersp` | 1482 | 2052 | 0 | 44% |
| 51 | `skinBumpIso` | 1413 | 2052 | 0 | 31% |
| 52 | `skinBumpPerspCull` | 1979 | 2047 | 0 | 43% |
| 53 | `skinBumpIsoCull` | 1626 | 2042 | 0 | 41% |
| 54 | `skinEnvPersp` | 1466 | 2052 | 0 | 46% |
| 55 | `skinEnvIso` | 1396 | 2052 | 0 | 40% |
| 56 | `skinEnvPerspCull` | 1958 | 2040 | 0 | 51% |
| 57 | `skinEnvIsoCull` | 1610 | 2044 | 0 | 58% |
| 58 | `skinBumpEnvPersp` | 1523 | 2051 | 0 | 46% |
| 59 | `skinBumpEnvIso` | 1454 | 2052 | 0 | 43% |
| 60 | `skinBumpEnvPerspCull` | 2020 | 2047 | 0 | 49% |
| 61 | `skinBumpEnvIsoCull` | 1667 | 2047 | 0 | 33% |
| 62 | `skinDualPersp` | 1430 | 2051 | 0 | 57% |
| 63 | `skinDualIso` | 1361 | 2052 | 0 | 31% |
| 64 | `skinDualPerspCull` | 1927 | 2047 | 0 | 53% |
| 65 | `skinDualIsoCull` | 1574 | 2043 | 0 | 40% |
| 66 | `uvTransformPersp` | 1388 | 2397 | 0 | 38% |
| 67 | `uvTransformIso` | 1369 | 2400 | 0 | 50% |
| 68 | `uvTransformPerspCull` | 1860 | 2126 | 0 | 34% |
| 69 | `uvTransformIsoCull` | 1508 | 2119 | 0 | 27% |
| 70 | `dualUvTransformPersp` | 1365 | 2383 | 0 | 43% |
| 71 | `dualUvTransformIso` | 1296 | 2400 | 0 | 34% |
| 72 | `dualUvTransformPerspCull` | 1862 | 2089 | 0 | 39% |
| 73 | `dualUvTransformIsoCull` | 1509 | 2109 | 0 | 31% |
| 74 | `skinUvTransformPersp` | 1478 | 2052 | 0 | 46% |
| 75 | `skinUvTransformIso` | 1459 | 2052 | 0 | 27% |
| 76 | `skinUvTransformPerspCull` | 1950 | 2046 | 0 | 33% |
| 77 | `skinUvTransformIsoCull` | 1598 | 2044 | 0 | 48% |
| 78 | `skinDualUvTransformPersp` | 1455 | 2052 | 0 | 35% |
| 79 | `skinDualUvTransformIso` | 1386 | 2052 | 0 | 32% |
| 80 | `skinDualUvTransformPerspCull` | 1952 | 2046 | 0 | 41% |
| 81 | `skinDualUvTransformIsoCull` | 1599 | 2045 | 0 | 37% |
| 82 | `lightmapPersp` | 1343 | 2388 | 0 | 39% |
| 83 | `lightmapPerspCull` | 1247 | 2400 | 0 | 63% |
| 84 | `patchPersp` | 1239 | 2400 | 0 | 80% |
| 85 | `multiPassTriangles` | 348 | 2400 | 0 | 100% |
| 86 | `multiPassLines` | 348 | 2400 | 0 | 100% |
| 87 | `uvTransformPerspLine` | 954 | 2397 | 0 | 52% |
| 88 | `uvTransformIsoLine` | 866 | 2400 | 0 | 44% |
