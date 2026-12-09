# Experiment 001 – Baseline Characterisation

## Objective

- To establish the characteristic emergent collective behaviour of _ShoalSim_ under a fixed reference configuration
- To determine the extent to which that behaviour varies between runs with different random seeds
- To establish a reference against which subsequent _One Factor At a Time_ (OFAT) experiments can be compared

## Method

### 1. Model Configuration

The following _Milling_ configuration:

| Parameter                     |         Value |
| ----------------------------- | ------------: |
| population                    |           100 |
| repulsion_radius              |           1.0 |
| orientation_radius            |           2.0 |
| attraction_radius             |          15.0 |
| speed                         |           3.0 |
| turn_rate                     |          70.0 |
| field_of_view                 |         270.0 |
| noise                         |           1.0 |
| width                         |         100.0 |
| height                        |          65.0 |
| boundary                      |      Periodic |
| headings                      |        Random |
| time_step                     |          0.05 |
| predator_enabled              |         false |
| predator_x_percent            |          50.0 |
| predator_y_percent            |          50.0 |
| predator_detection_radius     |          10.0 |
| predator_avoidance_weight     |           3.0 |
| predator_avoidance_exponent   |           1.0 |
| predator_mode                 | Nearest group |
| predator_chase_headings       |       Aligned |
| predator_chase_speed          |           4.0 |
| predator_chase_turn_rate      |          90.0 |
| predator_chase_radius         |          20.0 |
| predator_chase_group_distance |           5.0 |
| predator_chase_interval       |          0.25 |
| escape_speed_multiplier       |           2.0 |
| escape_acceleration           |           4.0 |
| social_escape_enabled         |         false |
| social_speed_threshold        |           1.2 |
| social_turn_threshold         |          30.0 |
| social_response_strength      |           2.0 |
| social_reaction_latency       |           0.0 |
| escape_recovery_timescale     |           0.0 |

- The software version should be recorded
- The preset should be captured for each run

### 2. Experimental Runs

- Five independent simulation runs should be completed
- The simulation and its random number generator (sed) should be reset before each run
- All model parameters should remain identical - only the random seed should change:

| Run | Random seed | Simulated duration |
| --- | ----------: | -----------------: |
| B01 |          42 |              300 s |
| B02 |         123 |              300 s |
| B03 |         456 |              300 s |
| B04 |         789 |              300 s |
| B05 |        2026 |              300 s |

- The seeds are arbitrary, predetermined replicate identifiers, that should be reused in subsequent OFAT experiments
- Simulated time should be used rather than wall-clock time
- Runs should not be terminated early because a particular behaviour has appeared

### 3. Observation and Recording

- Fish positions and headings should be captured every 10 simulation steps, using _ShoalSim's_ run recording interval
- The first 120 seconds should be considered an initialisation and transient-behaviour period
- The interval from 120 seconds up to, but not including, 300 seconds represent the primary analysis window
- The entire run should be observed visually, noting the emergence, persistence, disappearance and recurrence of collective behaviours
- The 300-second duration and 120-second transient period are provisional experimental choices
- If trajectories have not settled by 120 seconds that finding should be reported rather than changing the window
- If longer runs are needed, the entire baseline protocol should be repeated consistently with the revised duration and window

### 4. Measures

| Metric                                | What it describes                                      | Interpretation                                                                           |
| ------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Polarisation (P)                      | Degree of common heading across the population         | Near 0: little net directional alignment. Near 1: strong common alignment.               |
| Rotational order (R)                  | Degree of coherent circulation around the shoal centre | Near 0: little net circulation around a common centre. Near 1: strong coherent rotation. |
| Mean nearest-neighbour distance (NND) | Mean distance from each fish to its nearest neighbour  | Lower values indicate closer local spacing; higher values indicate looser local spacing. |

### 5. Presentation of Results

- Produce one summary table as follows, using only values lying in the primary analysis window:

| Metric                             | B01 | B02 | B03 | B04 | B05 | Mean | Minimum | Maximum | SD  |
| ---------------------------------- | --- | --- | --- | --- | --- | ---- | ------- | ------- | --- |
| Mean Polarisation                  |     |     |     |     |     |      |         |         |     |
| Minimum Polarisation               |     |     |     |     |     |      |         |         |     |
| Maximum Polarisation               |     |     |     |     |     |      |         |         |     |
| Polarisation SD                    |     |     |     |     |     |      |         |         |     |
| Mean Rotational Order              |     |     |     |     |     |      |         |         |     |
| Minimum Rotational Order           |     |     |     |     |     |      |         |         |     |
| Maximum Rotational Order           |     |     |     |     |     |      |         |         |     |
| Rotational Order SD                |     |     |     |     |     |      |         |         |     |
| Mean Nearest Neighbour Distance    |     |     |     |     |     |      |         |         |     |
| Minimum Nearest Neighbour Distance |     |     |     |     |     |      |         |         |     |
| Maximum Nearest Neighbour Distance |     |     |     |     |     |      |         |         |     |
| Nearest Neighbour Distance SD      |     |     |     |     |     |      |         |         |     |

- Note dominant behaviour and any notable transitions
- Generate the following time-series plots for each run:
  - Polarisation vs. simulation time
  - Rotational order vs. simulation time
  - NND vs simulation time

### 6. Command Line

- The following command line should be used to run the simulation:

```bash
python -m shoalsim.cli -A -S \
    -p simulation.json -t 300 \
    -r recording.json \
    -a analysis.json \
    -o analysis.xlsx \
    -c "Polarisation (unitless)" polarisation.png \
    -c "Rotational order (unitless)" rotation.png \
    -c "Mean nearest-neighbour distance (BL)" nng.png
```

- The filenames should be replaced with the full-paths to the files as follows:

| Filename         | Direction | Contents                                      |
| ---------------- | --------- | --------------------------------------------- |
| simulation.json  | Input     | The simulation preset file                    |
| recording.json   | Output    | The run recording file                        |
| analysis.json    | Input     | The analysis preset file                      |
| analysis.xlsx    | Output    | The exported analysis results spreadsheet     |
| polarisation.png | Output    | The exported polarisation chart               |
| rotation.png     | Output    | The exported rotational order chart           |
| nnd.png          | Output    | The exported nearest-neighbour distance chart |

## Interpretation

### 1. Identifying the Collective Behavioural State

Interpret polarisation and milling order together, supported by nearest-neighbour distance and visual observation.

| Behaviour                          | Polarisation | Milling order | Visual characteristics                                                     |
| ---------------------------------- | ------------ | ------------- | -------------------------------------------------------------------------- |
| Disordered shoal                   | Low          | Low           | Aggregation with little coordinated heading or circulation                 |
| Milling                            | Usually low  | High          | Coherent rotation about a common centre                                    |
| Polarised school                   | High         | Usually low   | Coordinated movement in a common direction                                 |
| Transitional or mixed state        | Variable     | Variable      | Switching behaviours, transient organisation or multiple groups            |
| Dispersed or fragmented population | Variable     | Variable      | No single cohesive shoal; isolated individuals or multiple distinct groups |

- Visual inspection remains important as, for example, multiple locally organised groups may cancel out in the reported global measures

### 2. Distinguishing Transient from Persistent Behaviour

- Examine the time-series plots and visual observations to identify how the population organises itself during the initial transient period
- Look for evidence that the population settles into a recognisable collective behaviour, such as milling or schooling
- Determine whether that behaviour is sustained throughout the primary analysis window or occurs only for short periods
- Look for significant fluctuations in the metrics that might indicate changes in collective behaviour
- Identify any repeated transitions between different behavioural states, such as switching between milling and schooling
- Distinguish minor fluctuations within an otherwise stable behavioural state from changes that represent a fundamentally different collective behaviour
- Compare the time-series plots with the temporal means
- Use visual observations to confirm whether changes in the metrics correspond to observable changes in collective behaviour

### 3. Assess Variability Between Seeds

Determine whether the five runs produce broadly similar behaviour or whether different initial conditions and randomised trajectories produce different outcomes:

- Similar trajectories and collective states suggest a repeatable baseline over the tested seeds
- Similar behavioural states with differing emergence times suggest robustness of the state but variability in its formation
- Distinct persistent collective states suggest sensitivity to initial conditions or randomised evolution
- Persistent transitions suggest that the baseline may be better characterised as a dynamic regime rather than a single stable state

### 5. Draw a Baseline Conclusion

The final experiment summary should answer four questions:

1. What collective behaviour or behaviours characterise the baseline?
2. How consistently do those behaviours emerge across the five seeds?
3. Are they persistent, transient or recurrent?
4. What range of metric values and qualitative behaviours should subsequent experiments use as their reference?

The experiment is successful if it establishes a useful, reproducible reference and documents its limitations, regardless of whether all five runs exhibit milling.
