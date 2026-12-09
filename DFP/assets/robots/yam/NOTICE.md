# YAM FK-only model provenance

`yam_fk.xml` is a modified FK-only derivative of:

- Repository: https://github.com/amazon-far/abc
- Source file: `assets/put_bottles/assets/i2rt_yam/yam.xml`
- Commit: `6bc6586721cf0c409ccee80f675a28de9b9b2f5e`
- Source SHA-256: `a797c4c27d1c074eb24b04d9cf13cef9a66589f135ebf35bb22f2be3b86f7d28`
- License: MIT License, copyright 2025 i2rt robotics

Modifications: removed mesh/material assets, all geoms, lights, finger
subtrees, equality constraints, actuators and keyframes. Retained the exact
six-axis body/joint chain, link inertials and `grasp_site` transform required
for standalone forward kinematics.

## Video-state visual model

`yam_visual.urdf` is a second derivative of the same pinned source and license.
It preserves the exact body poses, six rotary joints, two prismatic finger
joints and 17 visual mesh placements, converted to URDF by
`scripts/prepare_abc_yam.py`. It omits inertials, collision geometry, sites,
actuators and equality constraints. Both fingers are mapped explicitly by
the filter instead of using the MJCF equality constraint.

Mesh files are fetched from that same commit into the ignored
`datasets/robot_models/yam/` directory by the preparation script. The URDF in
this directory is a reference artifact; run the script to obtain the complete
loadable model alongside its meshes and upstream license.

Check 2 algorithm reference supplied by the user: the reference
implementation. The integration follows its triangle silhouettes, unioned
SAM3 masks and overlap/aggregation definitions, using this project's
kinematics, timestamp decoder and filter contracts.
