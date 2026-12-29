# Release atlas: 49 steps, three paths

The current speaking result is [Tern in the station uniform](station.md), a fixed-camera 2.5D shot with arms folded. This atlas documents a separate historical 3D rig experiment.

[Return to the historical sweep](README.md#release) · [Baseline linear](#baseline) · [Staged candidate](#staged) · [New head + tuck](#new) · [Sample counts](#counts)

Open a sheet to see the full 480 × 480 views. Read left to right in seven columns, then down. Each number replaces one slider step. Switch sheets at the same number to change camera or trajectory. All six sheets show grey clay under matched cameras.

| Jump | 1 | 3 | 6 | 25 | 49 |
|---|---|---|---|---|---|
| Pose | Held | First total peak | Tracked peak | Release | Return |
| Row, column | 1, 1 | 1, 3 | 1, 6 | 4, 4 | 7, 7 |

Peak labels refer to the linear baseline. Compare each candidate directly with that baseline.

<a name="baseline"></a>

## Baseline linear

Direct interpolation from the guarded hold. The return exactly mirrors the first 25 poses. Watch the wrists as the forearms separate.

| Front · 0° | Quarter · 42° |
|---|---|
| [![Baseline linear, front steps 1 to 49](images/baseline-front.webp)](images/baseline-front.webp) | [![Baseline linear, quarter steps 1 to 49](images/baseline-quarter.webp)](images/baseline-quarter.webp) |

<a name="staged"></a>

## Staged candidate

The return mirrors the outbound controls. Each pose was evaluated independently. Compare the smaller crossing counts with the larger peak stretch.

| Front · 0° | Quarter · 42° |
|---|---|
| [![Staged candidate, front steps 1 to 49](images/staged-front.webp)](images/staged-front.webp) | [![Staged candidate, quarter steps 1 to 49](images/staged-quarter.webp)](images/staged-quarter.webp) |

<a name="new"></a>

## New head + tuck

The combined path changes both the head and the tuck. The repaired path clears sampled left-hand/torso crossings while retaining other collisions. See the [earlier path beside the repair](images/combined-motion.webp).

| Front · 0° | Quarter · 42° |
|---|---|
| [![New head + tuck, front steps 1 to 49](images/new-front.webp)](images/new-front.webp) | [![New head + tuck, quarter steps 1 to 49](images/new-quarter.webp)](images/new-quarter.webp) |

<a name="counts"></a>

## Sample counts

Each entry gives the viewer percentage, then **tracked / total / elbow-local** triangle pairs. The staged column also gives peak edge stretch, the only series with stretch in every slider readout. For example, linear sample 3 has 845 tracked and 858 total crossings. The elbow-local count uses the motion labels, which differ from the static fold audit.

**Two clocks:** linear and staged show outward progress from 0% to 100% and back. New head + tuck reports progress through the whole cycle. Its 50% marks release and 100% marks the returned hold. Compare by sample number. Percentages follow the original display rounding.

| Step | Baseline linear | Staged candidate | New head + tuck |
|---:|---|---|---|
| 1 | 0% · 189/230/53 | 0% · 189/230/53 · 2.600× | 0% · 185/204/55 |
| 2 | 4% · 660/690/64 | 4% · 188/213/53 · 2.651× | 2% · 184/201/52 |
| 3 | 8% · 845/858/72 | 8% · 184/209/54 · 2.717× | 4% · 186/208/55 |
| 4 | 13% · 738/744/51 | 13% · 179/207/57 · 2.883× | 6% · 178/202/59 |
| 5 | 17% · 659/659/94 | 17% · 181/207/61 · 2.967× | 8% · 174/200/58 |
| 6 | 21% · 858/858/139 | 21% · 180/197/56 · 2.907× | 10% · 174/191/51 |
| 7 | 25% · 771/771/40 | 25% · 180/199/58 · 2.843× | 13% · 175/194/53 |
| 8 | 29% · 678/678/28 | 29% · 169/191/54 · 2.811× | 15% · 169/189/53 |
| 9 | 33% · 517/517/24 | 33% · 173/173/32 · 2.739× | 17% · 172/172/32 |
| 10 | 38% · 466/466/17 | 38% · 161/161/30 · 2.664× | 19% · 161/161/30 |
| 11 | 42% · 428/428/0 | 42% · 153/153/25 · 2.582× | 21% · 152/152/25 |
| 12 | 46% · 422/422/0 | 46% · 129/129/0 · 2.513× | 23% · 129/129/0 |
| 13 | 50% · 411/411/0 | 50% · 127/127/0 · 2.444× | 25% · 127/127/0 |
| 14 | 54% · 436/436/0 | 54% · 127/127/0 · 2.372× | 27% · 127/127/0 |
| 15 | 58% · 363/363/0 | 58% · 123/123/0 · 2.300× | 29% · 123/123/0 |
| 16 | 63% · 332/332/0 | 63% · 115/115/0 · 2.231× | 31% · 115/115/0 |
| 17 | 67% · 338/338/0 | 67% · 113/113/0 · 2.166× | 33% · 113/113/0 |
| 18 | 71% · 487/487/0 | 71% · 105/105/0 · 2.103× | 35% · 105/105/0 |
| 19 | 75% · 428/428/0 | 75% · 105/105/0 · 2.040× | 38% · 105/105/0 |
| 20 | 79% · 537/537/0 | 79% · 103/103/0 · 1.976× | 40% · 103/103/0 |
| 21 | 83% · 402/402/0 | 83% · 103/103/0 · 1.911× | 42% · 103/103/0 |
| 22 | 88% · 366/366/0 | 88% · 103/103/0 · 1.845× | 44% · 103/103/0 |
| 23 | 92% · 264/264/0 | 92% · 103/103/0 · 1.777× | 46% · 103/103/0 |
| 24 | 96% · 110/110/0 | 96% · 104/104/0 · 1.711× | 48% · 104/104/0 |
| 25 | 100% · 104/104/0 | 100% · 104/104/0 · 1.630× | 50% · 104/104/0 |
| 26 | 96% · 110/110/0 | 96% · 104/104/0 · 1.711× | 52% · 104/104/0 |
| 27 | 92% · 264/264/0 | 92% · 103/103/0 · 1.777× | 54% · 103/103/0 |
| 28 | 88% · 366/366/0 | 88% · 103/103/0 · 1.845× | 56% · 103/103/0 |
| 29 | 83% · 402/402/0 | 83% · 103/103/0 · 1.911× | 58% · 103/103/0 |
| 30 | 79% · 537/537/0 | 79% · 103/103/0 · 1.976× | 60% · 103/103/0 |
| 31 | 75% · 428/428/0 | 75% · 105/105/0 · 2.040× | 63% · 105/105/0 |
| 32 | 71% · 487/487/0 | 71% · 105/105/0 · 2.103× | 65% · 105/105/0 |
| 33 | 67% · 338/338/0 | 67% · 113/113/0 · 2.166× | 67% · 113/113/0 |
| 34 | 63% · 332/332/0 | 63% · 115/115/0 · 2.231× | 69% · 115/115/0 |
| 35 | 58% · 363/363/0 | 58% · 123/123/0 · 2.300× | 71% · 123/123/0 |
| 36 | 54% · 436/436/0 | 54% · 127/127/0 · 2.372× | 73% · 127/127/0 |
| 37 | 50% · 411/411/0 | 50% · 127/127/0 · 2.444× | 75% · 127/127/0 |
| 38 | 46% · 422/422/0 | 46% · 129/129/0 · 2.513× | 77% · 129/129/0 |
| 39 | 42% · 428/428/0 | 42% · 153/153/25 · 2.582× | 79% · 152/152/25 |
| 40 | 38% · 466/466/17 | 38% · 161/161/30 · 2.664× | 81% · 161/161/30 |
| 41 | 33% · 517/517/24 | 33% · 173/173/32 · 2.739× | 83% · 172/172/32 |
| 42 | 29% · 678/678/28 | 29% · 169/191/54 · 2.811× | 85% · 169/189/53 |
| 43 | 25% · 771/771/40 | 25% · 180/199/58 · 2.843× | 88% · 175/194/53 |
| 44 | 21% · 858/858/139 | 21% · 180/197/56 · 2.907× | 90% · 174/191/51 |
| 45 | 17% · 659/659/94 | 17% · 181/207/61 · 2.967× | 92% · 174/200/58 |
| 46 | 13% · 738/744/51 | 13% · 179/207/57 · 2.883× | 94% · 178/202/59 |
| 47 | 8% · 845/858/72 | 8% · 184/209/54 · 2.717× | 96% · 186/208/55 |
| 48 | 4% · 660/690/64 | 4% · 188/213/53 · 2.651× | 98% · 184/201/52 |
| 49 | 0% · 189/230/53 | 0% · 189/230/53 · 2.600× | 100% · 185/204/55 |

[Baseline](#baseline) · [Staged](#staged) · [Head + tuck](#new) · [Back to the review](README.md#guide)
