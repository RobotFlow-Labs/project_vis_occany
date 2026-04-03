# PRD-06: ROS2 Integration

> Module: VIS-OCCANY | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective
VIS-OCCANY plugs into ANIMA runtime graphs through a ROS2 node that consumes camera streams and publishes occupancy outputs.

## Context (from paper)
The paper targets autonomous-driving-style urban perception. In ANIMA, that requires a ROS2-facing integration so occupancy can be consumed by downstream components without embedding model logic into orchestration code.

**Paper reference**: Sec. 1, Sec. 3.3

## Acceptance Criteria
- [ ] ROS2 message contract is defined for image bundles and occupancy output.
- [ ] Node supports sequence and surround-view modes.
- [ ] Launch file wires model settings and checkpoint paths.
- [ ] A local simulation test validates topic IO without requiring real sensors.
- [ ] Test: `uv run pytest tests/test_ros2_contracts.py -v` passes.

## Files to Create
| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `ros2/anima_vis_occany_node.py` | ROS2 runtime node | Sec. 3.3 | ~180 |
| `ros2/messages.py` | message conversion helpers | — | ~120 |
| `ros2/launch/vis_occany.launch.py` | launch file | — | ~80 |
| `tests/test_ros2_contracts.py` | contract tests | — | ~90 |

## Architecture Detail (from paper)
### Inputs
- synchronized RGB topics
- optional trajectory or prompt topics

### Outputs
- occupancy grid topic
- semantic occupancy topic
- debug point-cloud / pose topics

### Algorithm
```python
class VisOccAnyNode(Node):
    def on_image_bundle(self, msg):
        bundle = convert_ros_to_bundle(msg)
        occ = self.pipeline.run(bundle)
        self.publisher.publish(convert_bundle_to_ros(occ))
```

## Dependencies
```toml
rclpy = ">=3.3"
sensor-msgs-py = ">=5.3"
numpy = ">=1.26"
```

## Data Requirements
| Asset | Size | Path | Download |
|-------|------|------|----------|
| occupancy checkpoints | runtime | `/mnt/forge-data/models/occany` | Hugging Face |

## Test Plan
```bash
uv run pytest tests/test_ros2_contracts.py -v
```

## References
- Paper: Sec. 1 "Introduction"
- Paper: Sec. 3.3 "OccAny Inference"
- Depends on: PRD-03
- Feeds into: PRD-07
