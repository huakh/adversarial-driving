# Design Document: Adversarial Vehicle Behavior System

## Overview

This document describes the design of a modular adversarial vehicle behavior generation system for HUGSIM. The system enables NPC vehicles to generate realistic, physics-compliant adversarial behaviors that challenge the ego vehicle while staying within road boundaries.

The design follows a modular architecture with five core components:
1. **PositionAnalyzer** - Computes relative position between NPC and ego
2. **BehaviorSelector** - Selects appropriate adversarial strategy based on position
3. **TrajectoryGenerator** - Generates physics-compliant trajectories for each behavior
4. **SafetyShield** - Enforces safety constraints (no active collision, road boundaries)
5. **MultiAgentCoordinator** - Coordinates multiple NPCs for complex scenarios

## HUGSIM Interface Compatibility

### Controller Interface Requirements

The `AdversarialController` must implement the HUGSIM controller interface as defined in `sim/utils/plan.py`:

```python
class AdversarialController:
    """
    HUGSIM-compatible adversarial vehicle controller.
    
    Interface contract (from sim/utils/plan.py):
    - Instantiated via: getattr(agent_controller, model.controller)(**model.controller_args)
    - Called via: controller.update(...) returning torch.Tensor [a, b, yaw, v]
    """
    
    def __init__(self, **controller_args):
        """
        Args:
            controller_args: Configuration dict from GUI, containing:
                - initial_speed: float (only required parameter from GUI)
                - (internal parameters auto-configured)
        """
        pass
    
    def update(
        self,
        state: torch.Tensor,        # [a, b, yaw, v] - current NPC state
        dt: float,                   # Time step (typically 0.2s)
        ego_state: torch.Tensor,     # [a, b, yaw, v] - ego current state
        ego_future: torch.Tensor,    # [T, 4] - ego predicted trajectory
        neighbors: torch.Tensor,     # [K, T, 4] - neighbor trajectories
        timestamp: float,            # Current simulation time
        path: torch.Tensor,          # [N, 3] - route waypoints [x, y, yaw]
        unified_map: UnifiedMap      # Map object for lane queries
    ) -> torch.Tensor:
        """
        Returns:
            next_state: torch.Tensor [a, b, yaw, v] - next NPC state
        """
        pass
    
    def get_phase(self) -> str:
        """Return current behavior phase for collision resolution priority."""
        pass
    
    def notify_shield_action(self, action_type: str, timestamp: float):
        """Called when global safety shield modifies this agent's trajectory."""
        pass
    
    def set_lane_graph(self, lane_graph: LaneGraph):
        """Inject lane graph for road boundary queries."""
        pass
```

### State Format

| Field | Index | Description | Unit |
|-------|-------|-------------|------|
| a | 0 | X position (local frame) | meters |
| b | 1 | Y position (local frame) | meters |
| yaw | 2 | Heading angle | radians |
| v | 3 | Speed | m/s |

Note: HUGSIM stores `[a, b, height, yaw, v]` internally but passes `[a, b, yaw, v]` to controllers.

### Integration Points

1. **Controller Registration**: Controller class must be importable from `workdir.adversarial_impl`
2. **plan_adversarial.py**: Modified planner that routes to `AdversarialController.update()`
3. **Global Safety Shield**: `planner._resolve_collisions()` applies after all controllers return
4. **LaneGraph Injection**: `planner._init_lane_graph()` calls `controller.set_lane_graph()`

### GUI Configuration

Per user requirement, GUI only exposes:
- Controller type: "AdversarialController"
- Initial speed: float (m/s)

All other parameters are auto-configured internally based on position analysis.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    AdversarialController                         │
│  (Main entry point - replaces monolithic coach.py)              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  Position    │───▶│  Behavior    │───▶│  Trajectory      │  │
│  │  Analyzer    │    │  Selector    │    │  Generator       │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│         │                   │                     │             │
│         │                   │                     ▼             │
│         │                   │            ┌──────────────────┐  │
│         │                   │            │  Safety          │  │
│         │                   │            │  Shield          │  │
│         │                   │            └──────────────────┘  │
│         │                   │                     │             │
│         ▼                   ▼                     ▼             │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │              MultiAgentCoordinator                       │   │
│  │  (Assigns roles, resolves conflicts between NPCs)        │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │    LaneGraph     │
                    │  (Road topology) │
                    └──────────────────┘
```

## Components and Interfaces

### 1. PositionAnalyzer

Computes the relative position of NPC to ego vehicle in the ego's reference frame.

```python
class RelativePosition(Enum):
    BEHIND = "behind"      # Longitudinal < -5m
    AHEAD = "ahead"        # Longitudinal > 5m
    LEFT = "left"          # |Longitudinal| <= 5m, Lateral > 1.5m
    RIGHT = "right"        # |Longitudinal| <= 5m, Lateral < -1.5m
    FAR = "far"            # Distance > 80m

@dataclass
class PositionInfo:
    position: RelativePosition
    longitudinal: float      # Distance along ego's heading (+ = ahead)
    lateral: float           # Distance perpendicular to ego's heading (+ = left)
    distance: float          # Euclidean distance
    same_lane: bool          # Whether in same lane as ego
    ego_lane_id: str         # Ego's current lane
    npc_lane_id: str         # NPC's current lane

class PositionAnalyzer:
    def analyze(
        self,
        npc_state: np.ndarray,    # [x, y, yaw, v]
        ego_state: np.ndarray,    # [x, y, yaw, v]
        lane_graph: LaneGraph
    ) -> PositionInfo:
        """Compute relative position in ego's reference frame."""
```

### 2. BehaviorSelector

Selects the appropriate adversarial behavior based on position and context.

```python
class AdversarialBehavior(Enum):
    CHASE = "chase"                    # Accelerate to approach from behind
    FOLLOW_CLOSE = "follow_close"      # Maintain close following distance
    CUTIN = "cutin"                    # Lane change into ego's path
    BRAKE = "brake"                    # Gradual braking ahead of ego
    SQUEEZE = "squeeze"                # Lateral pressure from side
    BLOCK = "block"                    # Continuous blocking (follow ego's lane changes)
    NOMINAL = "nominal"                # Normal IDM driving

@dataclass
class BehaviorPlan:
    behavior: AdversarialBehavior
    target_lane: str                   # Target lane for maneuver
    target_speed: float                # Target speed
    urgency: float                     # 0-1, affects aggressiveness

class BehaviorSelector:
    def select(
        self,
        position_info: PositionInfo,
        npc_state: np.ndarray,
        ego_state: np.ndarray,
        ego_prediction: np.ndarray,    # [T, 4] ego future trajectory
        current_behavior: AdversarialBehavior,
        lane_graph: LaneGraph
    ) -> BehaviorPlan:
        """Select behavior based on position and context."""
```

**Behavior Selection Logic:**

| Position | Primary Behavior Sequence |
|----------|--------------------------|
| BEHIND   | CHASE → FOLLOW_CLOSE → CUTIN → BRAKE → BLOCK |
| AHEAD    | CUTIN (to ego's lane) → BRAKE → BLOCK |
| LEFT/RIGHT | CHASE → CUTIN → BRAKE → BLOCK |
| FAR      | NOMINAL (until closer) |

### 3. TrajectoryGenerator

Generates physics-compliant trajectories for each behavior type.

```python
@dataclass
class Trajectory:
    waypoints: np.ndarray      # [T, 4] - x, y, yaw, v
    dt: float                  # Time step
    is_valid: bool             # Whether trajectory is feasible
    behavior: AdversarialBehavior

class TrajectoryGenerator:
    def __init__(
        self,
        max_accel: float = 5.0,
        max_decel: float = 6.0,
        max_speed: float = 50.0,
        min_speed: float = 2.0,
        max_steer_rate: float = 0.5,
        lane_width: float = 3.5
    ):
        self.constraints = PhysicsConstraints(...)
    
    def generate(
        self,
        npc_state: np.ndarray,
        behavior_plan: BehaviorPlan,
        ego_state: np.ndarray,
        ego_prediction: np.ndarray,
        lane_graph: LaneGraph,
        horizon: float = 4.0       # Planning horizon in seconds
    ) -> Trajectory:
        """Generate trajectory for the given behavior."""
```

**Trajectory Generation Methods:**

1. **CHASE**: Accelerate toward ego's predicted position
2. **FOLLOW_CLOSE**: Maintain 3-5m gap behind ego
3. **CUTIN**: Polynomial lane change trajectory
4. **BRAKE**: Gradual deceleration (max -4 m/s²)
5. **SQUEEZE**: Lateral movement toward ego's lane
6. **BLOCK**: Follow ego's lane changes with offset
7. **NOMINAL**: IDM car-following model

### 4. SafetyShield

Enforces safety constraints on all trajectories.

```python
@dataclass
class SafetyResult:
    is_safe: bool
    violation_type: Optional[str]    # "active_collision", "road_boundary", "stop_blocking"
    corrected_trajectory: Optional[Trajectory]

class SafetyShield:
    def __init__(
        self,
        min_ttc: float = 1.0,
        min_speed: float = 2.0,
        road_margin: float = 0.5
    ):
        pass
    
    def check(
        self,
        trajectory: Trajectory,
        ego_prediction: np.ndarray,
        lane_graph: LaneGraph,
        other_npcs: List[np.ndarray]
    ) -> SafetyResult:
        """Check trajectory against all safety constraints."""
    
    def _check_active_collision(self, traj, ego_pred) -> bool:
        """Return True if NPC would actively collide with ego."""
    
    def _check_road_boundary(self, traj, lane_graph) -> bool:
        """Return True if trajectory stays within road."""
    
    def _check_stop_blocking(self, traj) -> bool:
        """Return True if NPC maintains minimum speed."""
```

**Safety Constraints:**

1. **No Active Collision**: TTC > 1.0s when approaching ego
2. **Road Boundary**: All waypoints within drivable area
3. **No Stop Blocking**: Speed > 2 m/s (except brief moments)
4. **Physics Limits**: Acceleration, velocity, steering within bounds

### 5. MultiAgentCoordinator

Coordinates multiple NPCs for complex adversarial scenarios.

```python
class NPCRole(Enum):
    BLOCKER = "blocker"      # Primary blocking vehicle
    SQUEEZER = "squeezer"    # Lateral pressure vehicle
    CHASER = "chaser"        # Rear pressure vehicle

@dataclass
class CoordinationPlan:
    role_assignments: Dict[str, NPCRole]
    trajectories: Dict[str, Trajectory]
    conflicts_resolved: bool

class MultiAgentCoordinator:
    def coordinate(
        self,
        npc_states: Dict[str, np.ndarray],
        ego_state: np.ndarray,
        ego_prediction: np.ndarray,
        lane_graph: LaneGraph
    ) -> CoordinationPlan:
        """Assign roles and coordinate trajectories for all NPCs."""
```

**Role Assignment Rules:**

| Scenario | Role Assignment |
|----------|----------------|
| 2 NPCs both BEHIND | Faster → BLOCKER (cutin first), Slower → SQUEEZER |
| 2 NPCs AHEAD + BEHIND | AHEAD → BLOCKER, BEHIND → SQUEEZER |
| 2 NPCs SIDE + BEHIND | SIDE → BLOCKER (cutin), BEHIND → SQUEEZER |
| 3+ NPCs | Closest to ego → BLOCKER, Others → SQUEEZER/CHASER |

## Data Models

### NPC State
```python
@dataclass
class NPCState:
    position: np.ndarray      # [x, y]
    yaw: float                # Heading angle
    velocity: float           # Speed
    lane_id: str              # Current lane
    behavior: AdversarialBehavior
    role: Optional[NPCRole]   # For multi-agent scenarios
```

### Physics Constraints
```python
@dataclass
class PhysicsConstraints:
    max_accel: float = 5.0        # m/s²
    max_decel: float = 6.0        # m/s²
    max_speed: float = 50.0       # m/s
    min_speed: float = 2.0        # m/s (for blocking)
    max_steer_rate: float = 0.5   # rad/s
    max_lateral_accel: float = 4.0  # m/s²
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Position Classification Correctness

*For any* NPC position and ego position, the PositionAnalyzer SHALL classify the relative position correctly based on the geometric relationship in the ego's reference frame.

**Validates: Requirements 1.1**

### Property 2: Position-to-Strategy Mapping

*For any* relative position classification, the BehaviorSelector SHALL return the correct initial behavior:
- BEHIND → CHASE
- AHEAD → CUTIN (to ego's lane) or BRAKE
- LEFT/RIGHT → CUTIN
- FAR → NOMINAL

**Validates: Requirements 1.2, 1.3, 1.4, 1.5**

### Property 3: Road Boundary Compliance

*For any* trajectory generated by TrajectoryGenerator, all waypoints SHALL be within the road boundary as defined by the LaneGraph.

**Validates: Requirements 2.1, 2.2, 2.5**

### Property 4: Physics Constraints Compliance

*For any* trajectory generated by TrajectoryGenerator:
- All accelerations SHALL be in [-6, 5] m/s²
- All velocities SHALL be in [-2, 50] m/s
- All steering rates SHALL be ≤ 0.5 rad/s
- Position changes between consecutive waypoints SHALL be continuous (no teleportation)

**Validates: Requirements 9.1, 9.2, 9.3, 9.4, 9.5**

### Property 5: No Active Collision

*For any* trajectory approved by SafetyShield, if the NPC is approaching the ego (relative velocity > 0), the Time-To-Collision SHALL be > 1.0 second.

**Validates: Requirements 3.6, 10.1, 10.2, 10.3**

### Property 6: Minimum Speed Maintenance

*For any* trajectory approved by SafetyShield during blocking behavior, the NPC speed SHALL remain ≥ 2 m/s for all but brief transition periods (< 2 seconds).

**Validates: Requirements 3.7, 11.1, 11.2, 11.3**

### Property 7: Multi-Agent Non-Collision

*For any* coordination plan produced by MultiAgentCoordinator, the trajectories of different NPCs SHALL maintain minimum separation distance (> 2m) at all times.

**Validates: Requirements 6.4, 6.5, 7.4, 8.3**

### Property 8: Role Assignment Completeness

*For any* multi-NPC scenario with 2+ NPCs, the MultiAgentCoordinator SHALL assign exactly one BLOCKER role and distribute remaining NPCs as SQUEEZER or CHASER.

**Validates: Requirements 6.1, 7.1, 8.1**

### Property 9: Ego Response Adaptation

*For any* change in ego vehicle state (acceleration, braking, lane change), the BehaviorSelector SHALL re-evaluate and potentially update the behavior plan within 0.5 seconds.

**Validates: Requirements 1.6, 15.1, 15.2, 15.3, 15.4**

### Property 10: Fallback Behavior

*For any* situation where no valid adversarial trajectory exists (road topology prevents, other vehicles block), the system SHALL fall back to NOMINAL (IDM) driving.

**Validates: Requirements 2.3, 12.1, 12.2, 12.3, 12.4**

## Error Handling

### Invalid Trajectory
When TrajectoryGenerator cannot produce a valid trajectory:
1. Log the failure reason
2. Return NOMINAL behavior trajectory
3. Set `is_valid = False` in Trajectory

### Road Boundary Violation
When SafetyShield detects boundary violation:
1. Attempt trajectory correction (bias away from boundary)
2. If correction fails, fall back to NOMINAL
3. Log violation for debugging

### Multi-Agent Conflict
When NPCs would collide:
1. Lower-priority NPC yields (SQUEEZER yields to BLOCKER)
2. If same priority, slower NPC yields
3. Log conflict resolution

### Ego State Invalid
When ego state is NaN or missing:
1. Use last valid ego state
2. If no valid state, use constant velocity prediction
3. Log warning

## Testing Strategy

### Unit Tests
- PositionAnalyzer: Test all position classifications with boundary cases
- BehaviorSelector: Test position-to-behavior mapping
- TrajectoryGenerator: Test each behavior type produces valid trajectories
- SafetyShield: Test each constraint independently
- MultiAgentCoordinator: Test role assignment logic

### Property-Based Tests
Using Hypothesis (Python PBT library):
- Property 1-10 as defined above
- Minimum 100 iterations per property
- Custom generators for NPC/ego states

### Integration Tests
- Single NPC scenarios (behind, ahead, side)
- Two NPC coordination scenarios
- Edge cases (road boundaries, intersections)
- Ego response scenarios (acceleration, braking, lane change)

### Test Configuration
```python
# pytest configuration for property tests
PROPERTY_TEST_ITERATIONS = 100
PROPERTY_TEST_TIMEOUT = 60  # seconds per property
```
