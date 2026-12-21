| **Documentation**| **Paper**|
|:----------------:|:--------:|
|[![](https://img.shields.io/badge/docs-stable-blue.svg)](https://SparqleSim.github.io/PauliPropagation.jl/stable/)[![](https://img.shields.io/badge/docs-dev-green.svg)](https://SparqleSim.github.io/PauliPropagation.jl/dev/)|[![Journal](https://img.shields.io/badge/Journal-PRX%20Quantum-b31b1b.svg)](https://journals.aps.org/prxquantum/abstract/10.1103/6vd7-l9bn)[![arXiv](https://img.shields.io/badge/arXiv-2505.21606-ca5f5f.svg)](https://arxiv.org/abs/2505.21606)|

# PauliPropagation.jl
`PauliPropagation.jl` is a Julia package for simulating Pauli propagation in quantum circuits and systems. It focuses on simulating the evolution of observables expressed in the Pauli basis under the action of unitary gates and non-unitary channels in a quantum circuit.

Unlike traditional simulators which simulate a circuit $\mathcal{E}$ evolving the state $\rho$ in the Schrödinger picture, Pauli propagation often adopts the Heisenberg picture, evolving an observable $O$ under $\mathcal{E}^\dagger$. This can be particularly efficient when the observables remain sparse or structured under evolution, and is useful for estimating expectation values such as $\text{Tr}\left[\rho \mathcal{E}^{\dagger}(O)\right]$, studying operator dynamics, and computing correlation functions.

Pauli propagation is related to the so-called (extended) stabilizer simulation, but is fundamentally different from, for example, tensor networks. It offers a distinct approach that can handle different regimes of quantum dynamics.

Implemented in Julia, `PauliPropagation.jl` combines high-performance computation (using features such as multiple dispatch) with an accessible and high-level interface. 
To get the most performance out of this library, read the *Performance Considerations* section below and study the [advanced performance notebook](https://github.com/SparqleSim/PauliPropagation.jl/blob/main/examples/advanced_performance.ipynb). 

## Installation

> Note the current package requires `Julia 1.10+`.

The `PauliPropagation.jl` package is registered and can be installed into your environment in the following way:
```julia
using Pkg
Pkg.add("PauliPropagation")
```

### Install from GitHub
If you want to install the latest code, you can install the package directly from the Github link.
For example, if you are working with a Jupyter notebook, run
```julia
using Pkg
Pkg.add(url="https://github.com/SparqleSim/PauliPropagation.jl.git", rev="branchname")
```
where you can use the keyword `rev="branchname"` to install development versions of the package.
We don't recommend using branches other than `main` or `dev`.

## Quick Start

You can find detailed example notebooks in the `examples` folder. We provide a brief example of how to use `PauliPropagation.jl`. 

The main data structures for computing evolving Pauli sums are:
- `PauliSum` for ease of use and robustness,
- `VectorPauliSum` for maximal single-threaded performance on gates defined in this library,
- `MultiPauliSum` for maximal multithreaded performance.

Consider simulating the dynamics of an operator $O=Z_{16}$ under the evolution of a unitary  channel $\mathcal{E}(\cdot) = U^\dagger \cdot U$ in a $n=32$ qubits system. We can easily define it via `PauliString`.

```julia
using PauliPropagation

nqubits = 32

observable = PauliString(nqubits, :Z, 16) # I...IZI...I
```

Our goal is to compute

```math
\text{Tr}[U^\dagger O U \rho].
```

A simple unitary $U$ is the brickwork circuit, composed of two qubit gates alternating neighbouring sites. We define the circuit connectivity by 

```julia
topology = bricklayertopology(nqubits; periodic=true)
```

where `periodic` specifies the boundary condition of the gates. The library has built-in circuits with e.g. a circuit containing alternating RX and RZZ Pauli gates on the topology. This can be defined by Trotterization of a transverse field Ising Hamiltonian with $l$ steps

```math
U = \prod_{a=1}^{l} \prod_{j=1}^n e^{-i dt   X_j} e^{-i dt Z_j Z_{j+1}}.
```

```julia
nlayers = 32 # l as above

circuit = tfitrottercircuit(nqubits, nlayers; topology=topology)
```

In our simulations, we can choose the circuit parameter $dt$

```julia
dt = 0.1 # time step

parameters = ones(countparameters(circuit)) * dt # all parameters
```
**Important:** The circuit and parameters are defined in the order that they would act in the Schrödinger picture. Within our `propagate()` function, the order will be _reversed_ to act on the observable. 

During the propagation via `propagate()`, we employ truncation strategies such as coefficient or weight truncations, these options can be specified as keywords. 

```julia
## the truncations
max_weight = 6 # maximum Pauli weight

min_abs_coeff = 1e-4 # minimal coefficient magnitude

# convert the PauliString to one of the Pauli sum options
init_pauli_sum = PauliSum(observable)
```
You can also convert to `VectorPauliSum(observable)` or `MultiPauliSum(VectorPauliSum(observable))` for performance.

```julia
## propagate through the circuit
pauli_sum = propagate(circuit, init_pauli_sum, parameters; max_weight, min_abs_coeff)
```
The output `pauli_sum` gives us an approximation of propagated Pauli strings

```math
U^\dagger O U \approx \sum_{\alpha} c_{\alpha} P_{\alpha}
```

Finally we can compute expectation values with an initial state such as $\rho = (|0 \rangle  \langle 0 |)^{\otimes n}$
```julia
## overlap with the initial state
overlapwithzero(pauli_sum)
# yields 0.154596728241...
```

This computation is efficient because the initial state can be written in terms of only $\mathbb{I}$ and $Z$ strings

```math
\rho = \left(\frac{\mathbb{I} + Z}{2}\right)^{\otimes n}
```

Therefore, the trace is equivalent to the sum over the coefficients of Pauli strings containing only `I` and `Z` Paulis, 

```math
\mathrm{Tr}[U^\dagger O U \rho] \approx \sum_{\alpha \in \{\mathbb{I}, Z\}\, \text{strings}} c_{\alpha}.
```

## Performance Considerations
A few tips to get the most performance out of PauliPropagation.jl, in particular in the `propagate(...)` function:
- Pretty much always use at least coefficient truncation via `propagate(...; min_abs_coeff)`. Start high (e.g., `1e-3`) and gradually decrease until expectation values stabilize.
- For common gates, the `VectorPauliSum` is currently more performant.
- If you can, start Julia with more threads, for example via `Julia -t 8` if you have 8 fast threads. `VectorPauliSum` is inherently multithreaded, which you can toggle off via `propagate(...; thread=false)` if you are multithreading outside `propagate()`. For small Pauli sums, single-threaded propagation can be faster, but at scale with many threads, multithreading can be an order of magnitude faster. 
- Maximize multithreading capabilities by wrapping your Pauli sum (ideally `VectorPauliSum`) into the `MultiPauliSum`.
- When propagating gate by gate or layer by layer, consider using the in-place `propagate!(...)` function that mutates the incoming `PauliSum`/`VectorPauliSum`.
- For maximal performance that may yield slightly different results to default behavior, you can import our `PauliPropagation.Performance` module and run `Performance.propagate!(...)`.
- Long sequences of commuting Pauli rotations can be packed into one layer via `PauliRotationLayer` and propagate more quickly. See more in the Features section below.

Take a look at the `examples/advanced_performance.ipynb` notebook for more details ([link](https://github.com/SparqleSim/PauliPropagation.jl/blob/main/examples/advanced_performance.ipynb)).
 

## Important Notes and Caveats
- Circuits are specified in the _Schrödinger_ picture, as if operated upon states. Behind the scenes, `propagate()` will (by default) apply the _adjoint_ circuit upon the passed `PauliSum` which is treated as the observable operator. The default can be changed by passing `heisenberg=false` to `propagate()`, though it will not make simulating dense quantum states efficient. 
- Schrödinger propagation via `heisenberg=false` is supported since version `0.7`, but not for all gates. So far, we natively support `PauliRotation`, `CliffordGate`, and `<:PauliNoise` gates. `ImaginaryPauliRotation` is _only_ supported with `heisenberg=false`.
- While Pauli propagation can, in principle, be used for _extended_ stabilizer simulation, we do not currently support sub-exponential strong simulation of stabilizer states.
- Sampling quantum states is currently not supported, but is coming soon.
- Many underlying data structures and functions can be used for other purposes involving Pauli operators.

All of the above can be addressed by writing the additional missing code due to the nice extensibility of Julia.

## Features 

### Automatic Gradients
`PauliPropagation.jl` has always been automatically differentiable via standard Julia libraries such as `ForwardDiff.jl` and `ReverseDiff.jl`. Starting version `0.8`, we provide a custom `rewindgradient(...)`  that only requires two propagation through the circuit and at most double the memory to compute an entire gradient vector. It is compatible with all truncations that are supported by `propagate()`. See the `8-automatic-differentiation.ipynb` notebook in the example folder ([link](https://github.com/SparqleSim/PauliPropagation.jl/blob/main/examples/8-automatic-differentiation.ipynb)). This design is adapted from the publication ``Backpropagating Pauli Propagation'' by Lin et al. (arXiv:2607.15184).

### Layers of Commuting Rotations
Starting with version `0.10`, Pauli rotations that commute with each other can be grouped into a layer. Pauli sums propagate through a layer in one pass rather than rotation by rotation, which can be considerably faster for large layers. An existing circuit with `PauliRotation` gates converts to a circuit containing `GateLayer`s via `torotationlayers`:

```julia
layered_circuit, layered_parameters = torotationlayers(circuit, parameters)
pauli_sum = propagate(layered_circuit, init_pauli_sum, layered_parameters; max_weight, min_abs_coeff)
```

Layers can also be built directly with `PauliRotationLayer`. **Important:** the parameter of a layer is a vector of all the parameters of the individual `PauliRotation` gates. Thus a valid parameter vector for a circuit `[PauliRotation(:X, 1), PauliRotationLayer([PauliRotation(:Z, 1), PauliRotation(:Z, 2)]), PauliRotation(:X, 2)]` would be `[0.2, [-1.2, 0.9], 2.4]`.


### Randomized Evolution
Starting with version `0.8`, we provide an `mcpropagate(...; max_size)` function. It propagates as usual, truncates if you pass truncation parameters, and when the number of terms exceeds `max_size`, it resamples down to a `resampling_size` (default `max_size / 2`) via an unbiased procedure. This in principle allows one to arbitrarily trade memory for averaging time, but note that all coefficients become increasingly large and inaccurate the more often it must resample. See the `mcpropagate.ipynb` notebook in the examples folder.


### Counting Pauli Strings
To inspect how many Pauli strings a propagation creates, prefix any expression that propagates with `@countpaulis` or `@peakpaulis`:

```julia
counts = @countpaulis psum = propagate(circuit, observable, parameters; min_abs_coeff)
peak = @peakpaulis rewindgradient(circuit, observable, parameters, overlapwithzero)
```

`@countpaulis` returns the number of Pauli strings after every applied gate (after merging and truncating), and `@peakpaulis` returns only the maximum. Both work with any function that propagates internally, including `propagate(...)`, `propagate!(...)`, `mcpropagate(...)`, and `rewindgradient(...)`. Importantly, tracking a function that multi-threads over parallel propagations can yield unexpected results.

### Yao.jl integration

Load `Yao` or `YaoBlocks` together with `PauliPropagation` to convert observables to Yao blocks:

```julia
using PauliPropagation, Yao

pstr = PauliString(10, :Z, 5)
yao_obs = paulipropagation2yao(pstr)   # e.g. put(10, 5 => Z)
psum = PauliSum([PauliString(10, :X, 1), PauliString(10, :Z, 2, 0.5)])
yao_ham = paulipropagation2yao(psum)
```

Circuits convert the same way:

```julia
thetas = randn(countparameters(circuit))
yao_circ = paulipropagation2yao(nqubits, circuit, thetas)
```

The inverse (`yao2paulipropagation`) remains in [YaoBlocks](https://github.com/QuantumBFS/Yao.jl) when its PauliPropagation extension is loaded.

## Upcoming Features
This package is still work-in-progress. You will probably find certain features that you would like to have and that are currently missing.\
Here are some features that we want to implement in the future. Feel free to contribute!
- **GPU acceleration**. Since version `0.7`, we provide a PauliPropagationCUDA extension in `ext/`. So far, it only works with `PauliRotation` gates and is not yet performant. 

## How to contribute
We have a Slack channel `#pauli-propagation` in the [Julia Slack](https://join.slack.com/t/julialang/shared_invite/zt-2zljxdwnl-kSXbwuwFHeERyxSD3iFJdQ).

If something bothers you or you want to propose an enhancement, please open an [Issue](https://github.com/SparqleSim/PauliPropagation.jl/issues) describing everything in detail.

For a concrete change of code, please fork this GitHub repository and submit a [Pull Request](https://github.com/SparqleSim/PauliPropagation.jl/pulls).

Otherwise, feel free to reach out to the developers!

## Authors

The main developer of this package is [Manuel S. Rudolph](https://github.com/MSRudolph) in the Quantum Information and Computation Laboratory of Prof. Zoë Holmes at EPFL, Switzerland.
Contact Manuel via manuel.rudolph@epfl.ch.

Further contributors to this package include [Yanting Teng](https://github.com/teng10), [Matteo D'Anna](https://github.com/MatteDAnna), [Tyson Jones](https://github.com/TysonRayJones), and [Su Yeon Chang](https://github.com/sychang42).
This package is the derivative of ongoing work at the Quantum Information and Computation lab at EPFL, supervised by Prof. Zoë Holmes.

For more specific code issues, bug fixes, etc. please open a [GitHub issue](https://github.com/SparqleSim/PauliPropagation.jl/issues).

## Citation

If you are publishing research using `PauliPropagation.jl`, please cite this library and our paper: 
```
@article{rudolph2026pauli,
  title={Pauli propagation: A computational framework for simulating quantum systems},
  author={Rudolph, Manuel S and Jones, Tyson and Teng, Yanting and Angrisani, Armando and Holmes, Zo{\"e}},
  journal={PRX Quantum},
  volume={7},
  number={3},
  pages={032001},
  year={2026},
  publisher={APS}
}
```

## Related publications
Some of the developers of this package are co-authors in the following papers using Pauli propagation and (at least parts of) this code.
If you are using our package, please consider citing some of these works:
- [Classical simulations of noisy variational quantum circuits](https://arxiv.org/abs/2306.05400)
- [Classical surrogate simulation of quantum systems with LOWESA](https://arxiv.org/abs/2308.09109)
- [Quantum Convolutional Neural Networks are (Effectively) Classically Simulable](https://arxiv.org/abs/2408.12739)
- [Classically estimating observables of noiseless quantum circuits](https://arxiv.org/abs/2409.01706)
- [Efficient quantum-enhanced classical simulation for patches of quantum landscapes](https://arxiv.org/abs/2411.19896)
- [Simulating quantum circuits with arbitrary local noise using Pauli Propagation](https://arxiv.org/abs/2501.13101)
- [Leveraging Symmetry Merging in Pauli Propagation](https://arxiv.org/abs/2512.12094)
- [Thermal State Simulation with Pauli and Majorana Propagation](https://www.arxiv.org/abs/2602.04878)
  
And more are coming up.
