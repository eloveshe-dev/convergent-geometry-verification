# Z-diagnostic trace-sector reproducibility package

This folder reproduces the numerical constants used in the paper's
`Z`-diagnostic trace-sector bound.

## Files

- `reproduce_zdiag_trace_constants.py`  
  High-precision root finding plus independent full-domain grid scans.
- `requirements_zdiag_trace.txt`  
  Minimal Python dependencies.
- `expected_output_zdiag_trace.txt`  
  Reference stdout generated with the command below.

## Environment

Python 3.10+ is recommended.

Install dependencies:

```bash
python -m pip install -r requirements_zdiag_trace.txt
```

## Reproduction command

```bash
python reproduce_zdiag_trace_constants.py --mp-dps 50 --grid 2001
```

The script checks:

1. all real roots of
   `12 u^5 - 16 u^4 - 5 u + 4 = 0`;
2. the admissible root `u_chi`;
3. `C_chi^mom` and its reciprocal;
4. the branch-switch root `u0` from
   `4u0^4 = (5-6u0)/(7-6u0)`;
5. all real roots of
   `36 u^5 - 56 u^4 - 15 u + 10 = 0`;
6. the admissible root `u_D`;
7. `C_D^mom` and its reciprocal;
8. independent grid scans over the full allowed domains.

Expected paper-level values are approximately

```text
u_chi      = 0.587154665461851
C_chi^mom  = 0.540981132231275
1/C_chi    = 1.84849330303906

u0          = 0.574841739516995
u_D         = 0.503918109388915
C_D^mom     = 0.280125772203455
1/C_D       = 3.56982505441771
```

Hence the conservative sufficient trace-sector interval is

```text
-1 < alpha_cl < 1.84849330303906...
```

## Scope

This package only reproduces the numerical optimization constants.
It does **not** establish the physical viability of the generic active
reduced branch. The reduced second-order closure failure follows from
the independent structural order gate `nabla R ~ partial^3 g`.
