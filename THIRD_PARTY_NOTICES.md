# Third-party resources

## GMR

Upstream: https://github.com/YanjieZe/GMR

Recorded revision: `25f56db79ac411258b377b6d4ccba0c8ff3372ac`.

The copied IK configurations and experimental source snapshots originate from GMR. Its copyright and license are retained at:

`experiments/0001_g1_walk_baseline/run_001/input_snapshot/third_party/GMR/LICENSE`.

The G1 model snapshot has its own retained license at:

`experiments/0001_g1_walk_baseline/run_001/input_snapshot/third_party/GMR/assets/unitree_g1/LICENSE`.

The complete upstream checkout and robot meshes are local dependencies, excluded from this repository. Setup instructions and the recorded upstream revision explain how to acquire them.

## AMASS / CMU

The user-supplied CMU archive includes the AMASS dataset license, retained in each populated category as `projects/<category>/LICENSE.txt`. It contains a No Distribution provision. Complete motion files and full experimental motion traces/previews are kept local and excluded from public Git synchronization. The repository retains preparation tools, file indexes, identifiers, hashes and experiment summaries.

Obtain the dataset through the original provider and follow its terms: https://amass.is.tue.mpg.de/ .

## SMPL-X

SMPL-X body model weights are user-acquired local dependencies and are not included in Git. The installation report records local provenance and hashes, not the weights. Obtain models and applicable terms from https://smpl-x.is.tue.mpg.de/ .
