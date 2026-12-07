[![GitHub issues](https://img.shields.io/github/issues/davewalker5/ShoalSim)](https://github.com/davewalker5/ShoalSim/issues)
[![Releases](https://img.shields.io/github/v/release/davewalker5/ShoalSim.svg?include_prereleases)](https://github.com/davewalker5/ShoalSim/releases)
[![License](https://img.shields.io/badge/License-mit-blue.svg)](https://github.com/davewalker5/ShoalSim/blob/main/LICENSE)
[![Language](https://img.shields.io/badge/language-python-blue.svg)](https://www.python.org)
[![GitHub code size in bytes](https://img.shields.io/github/languages/code-size/davewalker5/ShoalSim)](https://github.com/davewalker5/ShoalSim/)

# Overview

<p align="center">
  <img src="https://github.com/davewalker5/ShoalSim/blob/main/diagrams/shoal-sim.png"
       alt="ShoalSim displaying 100 simulated fish exhibiting milling behaviour"
       width="100%">
  <br>
  <em>ShoalSim displaying 100 simulated fish exhibiting milling behaviour,
      forming a rotating aggregation around a relatively open central region.</em>
</p>

_ShoalSim_ is an interactive, agent-based simulation of collective behaviour in fish shoals and schools, developed in Python with a PySide6 graphical user interface.

Rather than prescribing the behaviour of a shoal as a whole, the simulation models the behaviour of individual fish responding to their neighbours according to a relatively small set of behavioural rules. Through these interactions, complex patterns of collective organisation can emerge, including disordered aggregation, milling and polarised schooling.

The application provides a configurable simulation environment in which users can explore how individual behavioural rules, movement constraints, perception, environmental boundaries and random variation influence collective behaviour.

## Scientific Background

_ShoalSim_ implements a two-dimensional adaptation of the three-zone model of collective animal behaviour described by Couzin et al. (2002), in which individuals respond to neighbouring fish through three principal behavioural mechanisms:

| Mechanism   | Description                                              |
| ----------- | -------------------------------------------------------- |
| Repulsion   | Avoiding excessive proximity to neighbouring individuals |
| Orientation | Adjusting direction to match neighbouring individuals    |
| Attraction  | Moving towards neighbouring individuals                  |

Repulsion takes precedence whenever a neighbouring fish is within the repulsion zone. Otherwise, orientation and attraction contribute equally to the preferred direction of movement when both are present.

The model extends these schooling mechanisms to incorporate predator avoidance, drawing on research by Vabø & Nøttestad (1997), Zheng et al. (2005), Herbert-Read et al. (2015) and Pertzelan et al. (2023).

| Mechanism                             | Description                                                                            |
| ------------------------------------- | -------------------------------------------------------------------------------------- |
| Local predator detection              | Detecting a predator within an individual's detection radius                           |
| Directional predator avoidance        | Developing a steering preference away from a detected predator                         |
| Distance-dependent avoidance strength | Increasing the strength of the avoidance response as a predator approaches             |
| Escape speed                          | Temporarily increasing swimming speed in response to a threat                          |
| Social transmission                   | Responding to escape behaviour exhibited by neighbouring individuals                   |
| Reaction latency                      | Introducing a delay before responding to socially transmitted escape cues              |
| Recovery                              | Gradually returning to normal swimming speed when escape stimuli are no longer present |

These mechanisms operate at the individual level, allowing collective antipredator behaviour to emerge through local interactions rather than through explicitly prescribed school-level manoeuvres.

Whilst the behavioural principles are informed by published scientific research, their mathematical representation and integration into the existing schooling model incorporate modelling choices specific to _ShoalSim_. The application does not attempt to reproduce any single published predator-avoidance model in its entirety.

The application is intended as a tool for exploring the emergence of collective behaviour and conducting reproducible computational experiments, rather than as a validated predictive model of the behaviour of any particular fish species.

Further details of the behavioural rules, mathematical formulations, implementation and supporting scientific literature are provided in the project [Wiki](https://github.com/davewalker5/ShoalSim/wiki).

## References

_ShoalSim_ draws on published scientific research into collective animal behaviour, fish schooling and the modelling and quantitative analysis of collective motion. The following references provide the scientific and mathematical background to the simulation model and its behavioural metrics.

The relationship between these sources and the methods implemented in _ShoalSim_, including adaptations and application-specific metrics, is described in the [ShoalSim Wiki](https://github.com/davewalker5/ShoalSim/wiki).

### Core Behavioural Rules

1. Couzin, I. D., Krause, J., James, R., Ruxton, G. D. & Franks, N. R. (2002). _Collective memory and spatial sorting in animal groups._ Journal of Theoretical Biology, 218(1), 1–11. [https://doi.org/10.1006/jtbi.2002.3065](https://doi.org/10.1006/jtbi.2002.3065)
2. Tunstrøm, K., Katz, Y., Ioannou, C. C., Huepe, C., Lutz, M. J. & Couzin, I. D. (2013). _Collective states, multistability and transitional behavior in schooling fish._ PLOS Computational Biology, 9(2), e1002915. [https://doi.org/10.1371/journal.pcbi.1002915](https://doi.org/10.1371/journal.pcbi.1002915)
3. Lopez, U., Gautrais, J., Couzin, I. D. & Theraulaz, G. (2012). _From behavioural analyses to models of collective motion in fish schools._ Interface Focus, 2(6), 693–707. [https://doi.org/10.1098/rsfs.2012.0033](https://doi.org/10.1098/rsfs.2012.0033)
4. Xue, T., Li, X., Lin, G., Escobedo, R., Han, Z., Chen, X. et al. (2023). _Tuning social interactions' strength drives collective response to light intensity in schooling fish._ PLOS Computational Biology, 19(11), e1011636. [https://doi.org/10.1371/journal.pcbi.1011636](https://doi.org/10.1371/journal.pcbi.1011636)
5. International Union of Pure and Applied Chemistry (IUPAC). _Radius of gyration._ Compendium of Chemical Terminology (the Gold Book). [https://doi.org/10.1351/goldbook.R05121](https://doi.org/10.1351/goldbook.R05121)

### Predator Avoidance

6. Vabø, R. & Nøttestad, L. (1997). An individual based model of fish school reactions: predicting antipredator behaviour as observed in nature. *Fisheries Oceanography*, **6**(3), 155–171. [https://doi.org/10.1046/j.1365-2419.1997.00037.x](https://doi.org/10.1046/j.1365-2419.1997.00037.x), [https://www.researchgate.net/publication/227815062_An_individual_based_model_of_fish_school_reactions_Predicting_antipredator_behaviour_as_observed_in_nature](https://www.researchgate.net/publication/227815062_An_individual_based_model_of_fish_school_reactions_Predicting_antipredator_behaviour_as_observed_in_nature)
7. Zheng, M., Kashimori, Y., Hoshino, O., Fujita, K. & Kambara, T. (2005). Behavior pattern (innate action) of individuals in fish schools generating efficient collective evasion from predation. *Journal of Theoretical Biology*, **235**(2), 153–167. [https://doi.org/10.1016/j.jtbi.2004.12.025](https://doi.org/10.1016/j.jtbi.2004.12.025), [https://pubmed.ncbi.nlm.nih.gov/15862586/](https://pubmed.ncbi.nlm.nih.gov/15862586/)
8. Herbert-Read, J. E., Buhl, J., Hu, F., Ward, A. J. W. & Sumpter, D. J. T. (2015). Initiation and spread of escape waves within animal groups. *Royal Society Open Science*, **2**, 140355. [https://doi.org/10.1098/rsos.140355](https://doi.org/10.1098/rsos.140355), [https://pmc.ncbi.nlm.nih.gov/articles/PMC4448869/](https://pmc.ncbi.nlm.nih.gov/articles/PMC4448869/)
9.  Pertzelan, A., Ariel, G. & Kiflawi, M. (2023). Schooling of light reflecting fish. *PLOS ONE*, **18**(7), e0289026. [https://doi.org/10.1371/journal.pone.0289026](https://doi.org/10.1371/journal.pone.0289026)

## Documentation

Further information, including a detailed description of the underlying simulation model, behavioural mechanisms, implementation decisions and scientific references, is available in the [ShoalSim Wiki](https://github.com/davewalker5/ShoalSim/wiki).

## Authors

- **Dave Walker** - _Initial work_

## Feedback

To report an issue or suggest an improvement, please use the project's [GitHub Issues](https://github.com/davewalker5/ShoalSim/issues) page.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
