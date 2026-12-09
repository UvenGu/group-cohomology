# Group cohomology of finite 2-groups

This C++20 library computes the dimensions of the cohomology groups $H^n(P;k)$ for a finite 2-group $P$ acting trivially on a finite field $k$ of characteristic two. To study a Sylow 2-subgroup, supply the subgroup itself as input. The library also gives access to the differentials in its minimal free resolution through a requested degree.

## Method

Starting with resolutions of cyclic groups, the library recursively builds a free resolution for an extension from resolutions of its kernel and quotient. The idea of using a twisted tensor product comes from Edgar H. Brown, Jr. For split extensions, the main reference is Stephen F. Siegel.

Even minimal input resolutions can yield a nonminimal twisted tensor product. A separate step cancels contractible summands corresponding to units in the differential matrices over $kP$. In the resulting minimal resolution, the free rank in degree $n$ equals $\dim_k H^n(P;k)$.

## Build

From the repository root, run `make` with a C++20 compiler and an `ar` archiver available. This produces the static library `libgroupcohomology.a`. Include [Morava.h](Morava.h) in your C++ program and link against the archive.

The default coefficient field is $\mathbb F_4$. To select $\mathbb F_{2^d}$ for $1 \le d \le 4$, set `coefficient_field_degree` in [finite_group.h](finite_group.h), run `make clean && make`, and recompile your program against the same headers.

## Example: the dihedral group of order eight

Save the following as `groups.json` in the repository root. It describes $D_8 = C_4 \rtimes C_2$. The nonidentity element of $C_2$ sends a generator of $C_4$ to its third power, and the factor set is zero. The kernel and quotient appear before the extension so their names can be resolved.

```json
{
  "schema_version": 1,
  "groups": [
    { "key": "C4", "abelian": [2] },
    { "key": "C2", "abelian": [1] },
    {
      "key": "D8",
      "extension": {
        "N": "C4",
        "Q": "C2",
        "rho": { "encoding": "cyclic_power", "multipliers": [1, 3] },
        "alpha": { "encoding": "zero" }
      }
    }
  ]
}
```

Save this as `example.cpp` alongside `groups.json`. It builds a minimal resolution through degree four and prints the cohomology dimension in each degree.

```cpp
#include "Morava.h"
#include <iostream>

int main()
{
    const auto groups = morava::load_group_database("groups.json");
    morava::ResolutionDatabase resolutions(groups);
    morava::ResolutionBuilder builder(groups, resolutions);

    constexpr std::size_t max_degree = 4;
    const auto id = builder.ensure("D8", max_degree);
    const auto& resolution = resolutions.store().at(id);
    for (std::size_t n = 0; n <= max_degree; ++n) {
        std::cout << n << "  " << morava::free_rank(resolution, n) << '\n';
    }
}
```

```sh
make
c++ -std=c++20 example.cpp libgroupcohomology.a -o example
./example
```

The two columns are the degree and the dimension over $k$.

```text
0  1
1  2
2  3
3  4
4  5
```

## References and acknowledgments

- Edgar H. Brown, Jr., [*Twisted Tensor Products, I*](https://doi.org/10.2307/1970101), *Annals of Mathematics* **69** (1959), 223–246.
- Stephen F. Siegel, [*On the cohomology of split extensions of finite groups*](https://www.eecis.udel.edu/~siegel/pubs/cosplit/), *Transactions of the American Mathematical Society* **349** (1997), 1587–1609.

The sparse linear algebra routines in [lin_kG.h](lin_kG.h) draw on Weinan Lin’s implementation.
