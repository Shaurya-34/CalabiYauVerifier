# Flux vacua verifier

Audits the Type IIB flux vacua dataset published at
<https://github.com/Hamada-Yuta/FluxVacuaSearch>.

## Rerun everything (PowerShell, from the repository root)

The upstream repository is data only: its scripts are never run or imported.
It is not committed here. Results were produced from upstream commit
`b6f958311d3032c56da0054c2333f8ba7af373fe`.

```powershell
git clone --depth 1 https://github.com/Hamada-Yuta/FluxVacuaSearch ext/FluxVacuaSearch
```

```powershell
uv venv --python 3.11 .venv
```

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

```powershell
.venv\Scripts\python.exe -m verifier.m0_reproduce
```

`--depth 1` fetches whatever is newest upstream. If it is no longer the commit
above, check it out with
`git -C ext/FluxVacuaSearch fetch --depth 1 origin b6f9583` and
`git -C ext/FluxVacuaSearch checkout FETCH_HEAD`.

## Milestone 0: reproduce the stored V

`V = e^K (4 taui^2 DtauW DtaubW + DZbW . KZZb . DZW)`, assembled as in the
scan's `gradient_P.py`; the stored `FunctionValue` is `abs(V)`.

`results/m0_reproduce.csv` compares 20 rows (seed 0: 10 SUSY, 10 not).
`relative_difference` is the larger of the float64 and mpmath differences
from the stored value. Gate: all below 1e-6.
