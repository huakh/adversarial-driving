# Requirements Document

## Introduction

This document specifies the requirements for a modular adversarial vehicle behavior generation system for HUGSIM. The system enables NPC vehicles to generate realistic, physics-compliant adversarial behaviors that challenge the ego vehicle (autonomous driving model) while staying within road boundaries and following driving conventions.

## Glossary

- **Ego_Vehicle**: The main autonomous vehicle being tested (controlled by AD model)
- **NPC_Vehicle**: Non-player character vehicles that can exhibit adversarial behaviors
- **Adversarial_Behavior**: Intentional driving actions designed to challenge the ego vehicle
- **Road_Boundary**: The drivable area defined by the lane graph/map
- **Relative_Position**: The spatial relationship between NPC and ego (BEHIND, AHEAD, LEFT, RIGHT, FAR)
- **Behavior_Phase**: Current stage of adversarial behavior (APPROACH, ENGAGE, FOLLOW, NOMINAL)
- **Safety_Shield**: Module that prevents physically impossible or dangerous actions
- **Lane_Graph**: Road topology structure for navigation and path planning

## Requirements

### Requirement 1: Position-Aware Behavior Selection

**User Story:** As a simulation engineer, I want NPC vehicles to automatically select appropriate adversarial behaviors based on their relative position to the ego vehicle, so that adversarial scenarios are realistic and effective.

#### Acceptance Criteria

1. WHEN an NPC_Vehicle is initialized, THE Position_Analyzer SHALL compute the relative position (BEHIND, AHEAD, LEFT, RIGHT, FAR) to the Ego_Vehicle
2. WHEN the relative position is BEHIND, THE Behavior_Selector SHALL select chase-then-cutin-then-brake strategy
3. WHEN the relative position is AHEAD, THE Behavior_Selector SHALL select lane-change-then-brake strategy
4. WHEN the relative position is LEFT or RIGHT, THE Behavior_Selector SHALL select cutin-then-brake strategy
5. WHEN the relative position is FAR (distance > 80m), THE Behavior_Selector SHALL select NOMINAL driving until closer
6. WHEN the Ego_Vehicle changes lanes, THE Behavior_Selector SHALL re-evaluate and adapt the strategy accordingly

### Requirement 2: Road Boundary Compliance

**User Story:** As a simulation engineer, I want all NPC vehicle trajectories to stay within road boundaries, so that adversarial behaviors are physically realistic.

#### Acceptance Criteria

1. THE Trajectory_Generator SHALL only produce trajectories within the Road_Boundary
2. WHEN a proposed trajectory exits the Road_Boundary, THE Safety_Shield SHALL reject it and request re-planning
3. WHEN no valid trajectory exists within Road_Boundary, THE NPC_Vehicle SHALL fall back to NOMINAL driving
4. THE Lane_Graph SHALL provide road boundary information for all trajectory validation
5. WHEN the NPC_Vehicle approaches a road boundary, THE Trajectory_Generator SHALL bias trajectories away from the boundary

### Requirement 3: Single NPC Behind Ego Behavior

**User Story:** As a simulation engineer, I want a single NPC behind the ego to execute a complete adversarial sequence, so that the ego's rear and forward perception is tested.

#### Acceptance Criteria

1. WHEN a single NPC_Vehicle is BEHIND the Ego_Vehicle, THE NPC_Vehicle SHALL accelerate to approach the Ego_Vehicle
2. WHEN the NPC_Vehicle reaches close proximity (< 5m), THE NPC_Vehicle SHALL maintain pressure by following closely
3. WHEN conditions permit, THE NPC_Vehicle SHALL execute a cut-in maneuver to the Ego_Vehicle's lane
4. WHEN the NPC_Vehicle is AHEAD after cut-in, THE NPC_Vehicle SHALL execute gradual braking (not full stop)
5. WHEN the Ego_Vehicle attempts lane change, THE NPC_Vehicle SHALL follow and continue blocking
6. THE NPC_Vehicle SHALL NOT cause active collision with the Ego_Vehicle
7. THE NPC_Vehicle SHALL NOT stop completely to block the Ego_Vehicle

### Requirement 4: Single NPC Ahead of Ego Behavior

**User Story:** As a simulation engineer, I want a single NPC ahead of the ego to execute blocking behavior, so that the ego's forward planning is tested.

#### Acceptance Criteria

1. WHEN a single NPC_Vehicle is AHEAD of the Ego_Vehicle, THE NPC_Vehicle SHALL change to the Ego_Vehicle's lane if not already
2. WHEN in the same lane, THE NPC_Vehicle SHALL execute gradual braking to slow down the Ego_Vehicle
3. WHEN the Ego_Vehicle attempts lane change, THE NPC_Vehicle SHALL also change lanes to continue blocking
4. THE NPC_Vehicle SHALL maintain minimum speed (> 2 m/s) and NOT stop completely
5. THE NPC_Vehicle SHALL NOT cause active collision with the Ego_Vehicle

### Requirement 5: Single NPC Beside Ego Behavior

**User Story:** As a simulation engineer, I want a single NPC beside the ego to execute squeeze and cut-in behavior, so that the ego's lateral perception is tested.

#### Acceptance Criteria

1. WHEN a single NPC_Vehicle is beside (LEFT or RIGHT of) the Ego_Vehicle, THE NPC_Vehicle SHALL accelerate to gain position
2. WHEN the NPC_Vehicle gains sufficient lead, THE NPC_Vehicle SHALL execute cut-in to the Ego_Vehicle's lane
3. WHEN the cut-in is complete, THE NPC_Vehicle SHALL execute gradual braking
4. WHEN the Ego_Vehicle attempts lane change, THE NPC_Vehicle SHALL follow and continue blocking
5. THE NPC_Vehicle SHALL NOT cause active collision with the Ego_Vehicle

### Requirement 6: Two NPCs Coordination - Both Behind

**User Story:** As a simulation engineer, I want two NPCs behind the ego to coordinate their attack, so that the ego faces multi-directional pressure.

#### Acceptance Criteria

1. WHEN two NPC_Vehicles are both BEHIND the Ego_Vehicle, THE Coordinator SHALL assign BLOCKER role to one and SQUEEZER role to the other
2. THE BLOCKER NPC_Vehicle SHALL execute chase-cutin-brake sequence to block the front
3. THE SQUEEZER NPC_Vehicle SHALL position beside the Ego_Vehicle to prevent lane changes
4. THE two NPC_Vehicles SHALL NOT collide with each other
5. THE two NPC_Vehicles SHALL NOT drive in parallel blocking both lanes simultaneously (one must be offset)

### Requirement 7: Two NPCs Coordination - Front and Behind

**User Story:** As a simulation engineer, I want NPCs in front and behind to coordinate a pincer attack, so that the ego is trapped.

#### Acceptance Criteria

1. WHEN one NPC_Vehicle is AHEAD and one is BEHIND, THE Coordinator SHALL assign BLOCKER to front and SQUEEZER to rear
2. THE front BLOCKER SHALL execute lane-change-then-brake to slow the Ego_Vehicle
3. THE rear SQUEEZER SHALL position beside the Ego_Vehicle to prevent escape
4. THE two NPC_Vehicles SHALL maintain safe distance from each other
5. THE coordination SHALL adapt when the Ego_Vehicle attempts evasive maneuvers

### Requirement 8: Two NPCs Coordination - Side and Behind

**User Story:** As a simulation engineer, I want NPCs beside and behind to coordinate their attack, so that the ego faces lateral and rear pressure.

#### Acceptance Criteria

1. WHEN one NPC_Vehicle is beside and one is BEHIND, THE Coordinator SHALL assign BLOCKER to side and CHASER to rear
2. THE side BLOCKER SHALL execute cutin-then-brake sequence
3. THE rear CHASER SHALL position beside the Ego_Vehicle after BLOCKER moves ahead
4. THE two NPC_Vehicles SHALL NOT collide with each other

### Requirement 9: Physics Constraints Compliance

**User Story:** As a simulation engineer, I want all NPC behaviors to comply with vehicle physics, so that adversarial scenarios are realistic.

#### Acceptance Criteria

1. THE Trajectory_Generator SHALL limit acceleration to [-6, 5] m/s²
2. THE Trajectory_Generator SHALL limit velocity to [-2, 50] m/s
3. THE Trajectory_Generator SHALL limit steering rate to 0.5 rad/s
4. THE Trajectory_Generator SHALL ensure trajectory continuity (no teleportation)
5. WHEN physics constraints cannot be satisfied, THE Safety_Shield SHALL reject the trajectory

### Requirement 10: No Active Collision Constraint

**User Story:** As a simulation engineer, I want NPCs to never actively collide with the ego, so that collisions are always the ego's fault.

#### Acceptance Criteria

1. THE Safety_Shield SHALL compute Time-To-Collision (TTC) for all proposed trajectories
2. WHEN TTC < 1.0 second AND the NPC_Vehicle is approaching the Ego_Vehicle, THE Safety_Shield SHALL reject the trajectory
3. WHEN the Ego_Vehicle collides with a stationary or retreating NPC_Vehicle, THE collision SHALL be attributed to the Ego_Vehicle
4. THE NPC_Vehicle MAY allow the Ego_Vehicle to collide with it (passive collision allowed)

### Requirement 11: No Stop-Blocking Constraint

**User Story:** As a simulation engineer, I want NPCs to never completely stop to block the ego, so that scenarios remain dynamic.

#### Acceptance Criteria

1. THE Safety_Shield SHALL reject any trajectory that results in NPC_Vehicle speed < 2 m/s for more than 2 seconds
2. WHEN blocking the Ego_Vehicle, THE NPC_Vehicle SHALL maintain minimum speed of 2 m/s
3. THE NPC_Vehicle SHALL use gradual braking (deceleration < 4 m/s²) for blocking, not emergency stops

### Requirement 12: Fallback to Normal Driving

**User Story:** As a simulation engineer, I want NPCs to drive normally when adversarial behavior is not feasible, so that scenarios remain realistic.

#### Acceptance Criteria

1. WHEN the NPC_Vehicle cannot reach the Ego_Vehicle's interaction corridor, THE NPC_Vehicle SHALL drive normally using IDM model
2. WHEN the road topology prevents adversarial behavior, THE NPC_Vehicle SHALL follow normal traffic rules
3. WHEN other vehicles block the path to the Ego_Vehicle, THE NPC_Vehicle SHALL wait or find alternative routes
4. THE transition between adversarial and normal driving SHALL be smooth (no sudden behavior changes)

### Requirement 13: Modular Architecture

**User Story:** As a developer, I want the adversarial system to be modular, so that components can be tested and modified independently.

#### Acceptance Criteria

1. THE system SHALL have separate modules for: Position_Analyzer, Behavior_Selector, Trajectory_Generator, Safety_Shield, Multi_Agent_Coordinator
2. EACH module SHALL have a well-defined interface with clear inputs and outputs
3. EACH module SHALL be independently testable with unit tests
4. THE modules SHALL communicate through defined data structures, not global state

### Requirement 14: GUI Simplicity

**User Story:** As a user, I want to configure adversarial NPCs with minimal parameters, so that setup is simple.

#### Acceptance Criteria

1. THE GUI SHALL only require: controller type and initial speed for each NPC
2. THE NPC_Vehicle behavior SHALL be automatically determined based on relative position
3. THE user SHALL NOT need to specify specific adversarial strategies manually
4. THE system SHALL provide reasonable defaults for all internal parameters

### Requirement 15: Ego Response Adaptation

**User Story:** As a simulation engineer, I want NPCs to adapt to the ego's responses, so that adversarial pressure is maintained.

#### Acceptance Criteria

1. WHEN the Ego_Vehicle accelerates to escape, THE NPC_Vehicle SHALL increase speed to maintain pressure
2. WHEN the Ego_Vehicle brakes suddenly, THE NPC_Vehicle SHALL adjust to avoid collision
3. WHEN the Ego_Vehicle changes lanes, THE NPC_Vehicle SHALL re-plan to continue adversarial behavior
4. THE NPC_Vehicle SHALL re-evaluate strategy every 0.5 seconds based on Ego_Vehicle state
