"""A second, independent implementation of the milestone 3 verdicts.

It shares no code with the first one: its own parser for the input files, its
own differentiation and code generation, mpmath's endpoint intervals instead of
arb balls, and its own Krawczyk and bisection. Nothing in this package may
import verifier.equations, verifier.model, verifier.krawczyk or flint.

What the two have in common is data (the input files, the dataset, the 50-digit
roots in results/) and the meaning of the names in the files, and the libraries
SymPy, mpmath, numpy and pandas.
"""
import os

# SymPy would otherwise use python-flint, the first implementation's interval
# library, for its integer arithmetic.
os.environ["SYMPY_GROUND_TYPES"] = "python"
