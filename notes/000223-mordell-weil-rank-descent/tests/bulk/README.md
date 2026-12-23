# Bulk comparisons

These scripts are the evidence behind the table in the note's README. They are not
part of `check.sh`: each one runs for minutes to hours and needs two things that the
library itself does not,

* **PARI/GP** through `cypari2` (`pip install cypari2`), as an independent oracle;
* **John Cremona's tables**, the files `allcurves.00000-09999` and `allgens.00000-09999`
  from [ecdata](https://github.com/JohnCremona/ecdata), in a folder named by `$ECDATA`
  (default `data`).

Each script takes a conductor bound and prints a line for every disagreement, then a
summary. The numbers quoted in the note came from:

```
ECDATA=... python3 tate.py 1500        # 28 158 models: local data at every bad prime
ECDATA=... python3 tors.py 1500        # 17 412 models: torsion subgroup and generators
ECDATA=... python3 isogeny.py 400      # 1 693 isogeny classes, compared by j-invariant
ECDATA=... python3 descent.py 1000     # 5 034 curves: dim Sel^2 and the rank bounds
ECDATA=... python3 heights.py 400      # 2 179 canonical heights, regulators, height bounds
ECDATA=... python3 driver.py 1000      # the whole algorithm against the tables
```
