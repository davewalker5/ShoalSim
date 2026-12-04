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

The application is intended as a tool for exploring the emergence of collective behaviour and conducting reproducible computational experiments, rather than as a validated predictive model of the behaviour of any particular fish species.

## References

_ShoalSim_ draws on published scientific research into collective animal behaviour, fish schooling and the modelling and quantitative analysis of collective motion. The following references provide the scientific and mathematical background to the simulation model and its behavioural metrics.

The relationship between these sources and the methods implemented in _ShoalSim_, including adaptations and application-specific metrics, is described in the [ShoalSim Wiki](https://github.com/davewalker5/ShoalSim/wiki).

1. Couzin, I. D., Krause, J., James, R., Ruxton, G. D. & Franks, N. R. (2002). _Collective memory and spatial sorting in animal groups._ Journal of Theoretical Biology, 218(1), 1–11. [https://doi.org/10.1006/jtbi.2002.3065](https://doi.org/10.1006/jtbi.2002.3065)

2. Tunstrøm, K., Katz, Y., Ioannou, C. C., Huepe, C., Lutz, M. J. & Couzin, I. D. (2013). _Collective states, multistability and transitional behavior in schooling fish._ PLOS Computational Biology, 9(2), e1002915. [https://doi.org/10.1371/journal.pcbi.1002915](https://doi.org/10.1371/journal.pcbi.1002915)

3. Lopez, U., Gautrais, J., Couzin, I. D. & Theraulaz, G. (2012). _From behavioural analyses to models of collective motion in fish schools._ Interface Focus, 2(6), 693–707. [https://doi.org/10.1098/rsfs.2012.0033](https://doi.org/10.1098/rsfs.2012.0033)

4. Xue, T., Li, X., Lin, G., Escobedo, R., Han, Z., Chen, X. et al. (2023). _Tuning social interactions' strength drives collective response to light intensity in schooling fish._ PLOS Computational Biology, 19(11), e1011636. [https://doi.org/10.1371/journal.pcbi.1011636](https://doi.org/10.1371/journal.pcbi.1011636)

5. International Union of Pure and Applied Chemistry (IUPAC). _Radius of gyration._ Compendium of Chemical Terminology (the Gold Book). [https://doi.org/10.1351/goldbook.R05121](https://doi.org/10.1351/goldbook.R05121)

## Documentation

Further information, including a detailed description of the underlying simulation model, behavioural mechanisms, implementation decisions and scientific references, is available in the [ShoalSim Wiki](https://github.com/davewalker5/ShoalSim/wiki).

## Authors

- **Dave Walker** - _Initial work_

## Feedback

To report an issue or suggest an improvement, please use the project's [GitHub Issues](https://github.com/davewalker5/ShoalSim/issues) page.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
