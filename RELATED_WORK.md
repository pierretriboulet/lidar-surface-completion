# Related work and implications for GeoComplete

This note is a research-positioning aid, not a novelty claim. The first GeoComplete V2 benchmark shows that the current network does not beat strong classical interpolation. The next iteration should be guided by the closest published work and should avoid presenting a generic U-Net, mask channel, or uncertainty head as novel.

## Closest elevation-map completion work

### Goga et al. (2026) — robot-centric elevation completion

J. Goga, M. Kovac, M. Dekan, J. Pavlovicova and F. Duchon, “Robot-Centric Elevation Map Completion with Sensor Geometry-Aware Augmentation and Uncertainty Estimation,” *Applied Sciences*, 16(16), 8262 (2026). [DOI](https://doi.org/10.3390/app16168262) · [reference implementation](https://github.com/michKovac/elevation-map-completion).

The work uses TartanGround depth-camera trajectories, a U-Net encoder-decoder, ray-cone masks that reproduce sensor-sector dropout, and a masked beta-NLL uncertainty objective. It reports 32,329 samples across five environments and a leave-one-environment-out protocol. The task is robot-centric depth sensing, not airborne geospatial DSM completion, but its sensor-aware missingness and uncertainty evaluation are directly relevant. Random cells and circular holes alone are not a sufficient model of acquisition gaps.

### Zhang et al. (2026) — mask-guided, frequency-aware sparse elevation completion

L. Zhang et al., “Mask-Guided Frequency-Aware Sparse Elevation Map Completion for Off-Road Vehicle Terrain Perception,” *Vehicles*, 8(11), 289 (4 November 2026). [DOI](https://doi.org/10.3390/vehicles8110289).

MGFE-Net uses four physical input channels: elevation, observation mask, selected-return count and within-cell height variance. A pooling-based enhancement module fuses coarse context with residual detail in a U-Net-like encoder-decoder; observed elevations are backfilled exactly. The paper evaluates spatially separated regions of RELLIS-3D sequence 00000. Its sensor and reference construction differ from the airborne DSM task, but it establishes that support and dispersion channels are important candidate inputs. GeoComplete currently uses interpolated elevation, mask and distance-to-observation; it does not yet expose count/variance information.

### Duan, Ge and He (2025) — geodesic distances for topographic LiDAR interpolation

X. Duan, Y. Ge and H. He, “Improve topographic LiDAR point cloud interpolation accuracy with geodesic distance,” *Remote Sensing of Environment*, 328, 114900 (1 October 2025). [DOI](https://doi.org/10.1016/j.rse.2025.114900) · [code and data](https://github.com/sanchopanza72/gvd_topographic).

This work argues that Euclidean distances can misrepresent correlation along undulating topographic surfaces and evaluates geodesic-distance variants of deterministic and geostatistical interpolation. It is especially relevant because the current GeoComplete results show local RBF and kriging outperforming the neural model. A geodesic or terrain-aware interpolation baseline is a necessary next comparator before claiming a learned method is competitive.

## Consequences for the next experiments

1. **Keep the problem definition precise.** GeoComplete is currently a 2.5D airborne LiDAR DSM completion task. It is not full 3D point-cloud completion and it is not robot-centric elevation mapping.
2. **Model the acquisition process.** Add scanline/flight-strip and clustered missingness in addition to random and circular holes. Where raw point metadata permits, derive masks from scan geometry rather than inventing arbitrary patterns.
3. **Expose support information without leakage.** Candidate features are observed-cell return count, local observed support density, and local height dispersion. Every feature must be computed only from points/cells that remain observed in the input; hidden target cells must contribute neither values nor counts.
4. **Strengthen classical baselines.** Compare fixed IDW/RBF/kriging with validation-tuned settings and, if reproducible, a geodesic-distance interpolation baseline. Tune only on validation regions, never on test regions.
5. **Treat uncertainty as a separate research problem.** A constant or poorly calibrated variance head is not useful. Evaluate interval coverage, width and NLL by missingness pattern and held-out region; reserve geographic calibration data or use an explicitly justified cross-region protocol.
6. **Prioritize independent regions over more tiles.** Tiles and repeated masks within one source region are not independent geographic replicates. Expand the number of source regions and report region-level results.

## Current working hypothesis

A useful next model should be a support-aware residual estimator that uses multiple interpolation priors and local measurement-support features, and that is trained with acquisition-aware masks. This is only a hypothesis. The current lower-learning-rate/augmentation run should be reviewed first; if it still fails to beat RBF/kriging, the project should pivot toward better data, geodesic or adaptive interpolation, or a more narrowly defined application rather than adding network depth.
