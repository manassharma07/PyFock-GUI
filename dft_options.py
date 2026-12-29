"""Option lists shared by the DFT pages: molecules, functionals, basis sets, D3 and embedding options."""

EXAMPLE_MOLECULES = {
    "Water": """3
Water molecule
O     0.000000    0.000000    0.117790
H     0.000000    0.755453   -0.471161
H     0.000000   -0.755453   -0.471161""",

    "Acetone": """10
Acetone molecule
O       0.000247197289657     -1.311344859924947      0.000033372829371
C       0.000008761532627     -0.103796835732344      0.000232428229233
C       1.285011287026515      0.689481114475586     -0.000005118102586
C      -1.285310305026895      0.688972899031773     -0.000008308924344
H       1.326033303131908      1.335179621002258     -0.879574382138206
H       1.324106820690737      1.339904097018082      0.876116213728557
H       2.136706543431990      0.014597477886500      0.002551051783708
H      -2.136748467815155      0.013761611436540      0.002550873429523
H      -1.326572603227431      1.334639056170679     -0.879590243114624
H      -1.324682534264540      1.339405821389821      0.876094109485741""",

    "Acetonitrile": """6
Acetonitrile molecule
N       1.238504335855378     -0.000002648443155     -0.000006432209062
C      -1.367114484335133      0.000020833177302      0.000019691866100
C       0.091462639284387      0.000004939432085     -0.000014578846105
H      -1.737603541725548     -0.830506551932429      0.597694569897051
H      -1.737658959168382     -0.102297452169442     -1.018057029309221
H      -1.737589980824850      0.932880879510178      0.420463777423243""",

    "Methane": """5
Methane molecule
C     0.000000    0.000000    0.000000
H     0.629118    0.629118    0.629118
H    -0.629118   -0.629118    0.629118
H    -0.629118    0.629118   -0.629118
H     0.629118   -0.629118   -0.629118""",

    "Benzene": """12
Benzene molecule
C     1.395890    0.000000    0.000000
C     0.697945    1.209021    0.000000
C    -0.697945    1.209021    0.000000
C    -1.395890    0.000000    0.000000
C    -0.697945   -1.209021    0.000000
C     0.697945   -1.209021    0.000000
H     2.482610    0.000000    0.000000
H     1.241305    2.149540    0.000000
H    -1.241305    2.149540    0.000000
H    -2.482610    0.000000    0.000000
H    -1.241305   -2.149540    0.000000
H     1.241305   -2.149540    0.000000""",

    "Ammonia": """4
Ammonia molecule
N     0.000000    0.000000    0.100000
H     0.945000    0.000000   -0.266000
H    -0.472500    0.818000   -0.266000
H    -0.472500   -0.818000   -0.266000""",

    "Carbon Dioxide": """3
Carbon dioxide molecule
C     0.000000    0.000000    0.000000
O     0.000000    0.000000    1.160000
O     0.000000    0.000000   -1.160000""",

    "Hydrogen Peroxide": """4
Hydrogen peroxide molecule
O     0.000000    0.000000    0.000000
O     1.450000    0.000000    0.000000
H     0.000000    0.930000    0.000000
H     1.450000   -0.930000    0.000000""",

    "Formaldehyde": """4
Formaldehyde molecule
C     0.000000    0.000000    0.000000
O     1.200000    0.000000    0.000000
H    -0.550000    0.940000    0.000000
H    -0.550000   -0.940000    0.000000""",

    "Hydrogen Cyanide": """3
Hydrogen cyanide molecule
H     0.000000    0.000000    0.000000
C     1.065000    0.000000    0.000000
N     2.232000    0.000000    0.000000""",

    "Acetylene": """4
Acetylene molecule
H     0.000000    0.000000    0.000000
C     0.601000    0.000000    0.000000
C     1.764000    0.000000    0.000000
H     2.365000    0.000000    0.000000""",

    "Ethylene": """6
Ethylene molecule
C     0.000000    0.000000    0.000000
C     1.339000    0.000000    0.000000
H    -0.540000    0.930000    0.000000
H    -0.540000   -0.930000    0.000000
H     1.879000    0.930000    0.000000
H     1.879000   -0.930000    0.000000""",

    "Ethane": """8
Ethane molecule
C     0.000000    0.000000    0.000000
C     1.540000    0.000000    0.000000
H    -0.540000    0.930000    0.000000
H    -0.540000   -0.930000    0.000000
H     0.000000    0.000000    1.090000
H     2.080000    0.930000    0.000000
H     2.080000   -0.930000    0.000000
H     1.540000    0.000000   -1.090000""",

    "Formic Acid": """5
Formic acid molecule
C     0.000000    0.000000    0.000000
O     1.200000    0.000000    0.000000
O    -0.600000    1.100000    0.000000
H     1.700000    0.900000    0.000000
H    -0.600000   -0.900000    0.000000""",

    "Hydrogen Sulfide": """3
Hydrogen sulfide molecule
S     0.000000    0.000000    0.000000
H     0.960000    0.000000    0.000000
H    -0.480000    0.830000    0.000000""",

    "Tetrahydrofuran": """13
Tetrahydrofuran molecule
O       1.216699382773870     -0.000516422279060     -0.000000629115220
C      -1.016993686921708     -0.728737145702576     -0.227053769599122
C      -1.016379073694511      0.729554513122363      0.227039749920194
C       0.395888395971846     -1.160306071902647      0.143905791563541
C       0.396849106350064      1.159943366322044     -0.143953936744947
H      -1.782338327214497     -1.336082444384147      0.254184465508221
H      -1.159922021048819     -0.787714532025205     -1.307880287340100
H      -1.781241112969484      1.337526054547069     -0.254174631443963
H      -1.159223957468540      0.788641683930875      1.307872257115590
H       0.441717113009142     -1.507461993885669      1.181993316376597
H       0.789985254249466     -1.947807118924544     -0.499943162908684
H       0.442962196586526      1.507022288075474     -1.182056728365057
H       0.791596740442480      1.947137848999537      0.499867568609654""",

    "Pyrrole": """10
Pyrrole molecule
N       0.003181105319591     -1.154989666506124      0.000060405177869
C      -1.117737448486888     -0.370847266235924     -0.000011684111207
C       1.119766547077291     -0.364686948222411      0.000018496752116
C      -0.713366217362578      0.937235325591941     -0.000096441964893
C       0.708206650120975      0.941149612298515     -0.000053474487459
H       0.005944376523274     -2.157707636293536     -0.000153625688957
H      -2.102541509509273     -0.805490708525106      0.000110657494436
H       2.106949265704444     -0.793899550618045      0.000097097601888
H      -1.362506178052089      1.796728992178547     -0.000156325233850
H       1.352603398906602      1.804207848609518     -0.000015105544776""",

    "Dimethyl Ether": """9
Dimethyl ether molecule
O       0.000004977280923      0.530020309529034     -0.000005108317779
C       1.164212882530410     -0.260593898872961      0.000001269096639
C      -1.164190191714442     -0.260612616856000     -0.000020896710708
H       1.210503469986643     -0.900685141083738      0.889522583088480
H       2.020207692369726      0.410753932008613      0.000001864695406
H       1.210505099946668     -0.900685096089216     -0.889519959770612
H      -1.210516092616227     -0.900663538561855      0.889526642712922
H      -1.210427870830911     -0.900750324054947     -0.889509722206098
H      -2.020199970977986      0.410716373006091     -0.000096671211569""",

    "AgCl": """2
AgCl molecule
Ag    0.000000    0.000000    0.000000
Cl    0.000000    0.000000    2.280000""",

    "AuCl": """2
AuCl molecule
Au    0.000000    0.000000    0.000000
Cl    0.000000    0.000000    2.230000""",

    "Cd dimer": """2
Cd dimer
Cd    0.000000    0.000000    0.000000
Cd    0.000000    0.000000    2.980000""",

}

# Radicals, triplets and other open shells for the Home page. The spin state that differs from PyFock's automatic one
# (even number of electrons: singlet, odd: doublet, single atom: its ground state) is in EXAMPLE_SPIN_STATES.
# Geometries: B3LYP/def2-TZVP, optimized with PyFock in the ground state; CrO: 1.62 Å (experiment: 1.615 Å).
OPEN_SHELL_MOLECULES = {
    "Oxygen (triplet)": """2
Oxygen molecule O2, triplet ground state
O     0.000000    0.000000   -0.602144
O     0.000000    0.000000    0.602144""",

    "Methyl radical": """4
Methyl radical CH3, doublet
C     0.000000    0.000000    0.000000
H     1.079000    0.000000    0.000000
H    -0.539500    0.934441    0.000000
H    -0.539500   -0.934441    0.000000""",

    "Allyl radical": """8
Allyl radical C3H5, doublet
C     0.000000    0.000000    0.433139
C     0.000000    1.225086   -0.202556
C     0.000000   -1.225086   -0.202556
H     0.000000    0.000000    1.519938
H     0.000000    1.295384   -1.283329
H     0.000000    2.150108    0.356381
H     0.000000   -1.295384   -1.283329
H     0.000000   -2.150108    0.356381""",

    "Methylene (triplet)": """3
Methylene CH2, triplet ground state
C     0.000000    0.000000   -0.059281
H     0.000000    0.996198    0.353187
H     0.000000   -0.996198    0.353187""",

    "Hydroxyl radical": """2
Hydroxyl radical OH, doublet
O     0.000000    0.000000   -0.057892
H     0.000000    0.000000    0.918868""",

    "Nitric oxide": """2
Nitric oxide NO, doublet
N     0.000000    0.000000   -0.610473
O     0.000000    0.000000    0.534464""",

    "Nitrogen dioxide": """3
Nitrogen dioxide NO2, doublet
N     0.000000    0.000000   -0.320839
O     0.000000    1.097625    0.140445
O     0.000000   -1.097625    0.140445""",

    "Water cation": """3
Water radical cation H2O+, charge +1, doublet
O     0.000000    0.000000   -0.064681
H     0.000000    0.825680    0.513309
H     0.000000   -0.825680    0.513309""",

    "Nitrogen atom": """1
Nitrogen atom, quartet ground state
N     0.000000    0.000000    0.000000""",

    "Chromium oxide": """2
Chromium oxide CrO, quintet ground state
Cr    0.000000    0.000000    0.000000
O     0.000000    0.000000    1.620000""",

    "Stretched hydrogen": """2
Stretched hydrogen molecule H2, broken-symmetry singlet
H     0.000000    0.000000   -1.500000
H     0.000000    0.000000    1.500000""",
}

# Entries of the page's charge field, spin menu (open_shell.choices) and starting moments.
EXAMPLE_SPIN_STATES = {
    "Oxygen (triplet)": {"spin": "3"},
    "Methylene (triplet)": {"spin": "3"},
    "Water cation": {"charge": 1},
    "Chromium oxide": {"spin": "free"},
    "Stretched hydrogen": {"spin": "1u", "moments": "1, -1"},
}

# The functionals offered, by family, and what PyFock's DFT(xc=...) receives for each: a name, or a list of
# LibXC IDs for those PyFock evaluates through pylibxc. Saved projects store the names on the left.
XC_FUNCTIONALS = {
    "LDA": "LDA",
    "SPW": "SPW",
    "SPWMOD": "SPWMOD",
    "SPZ": "SPZ",
    "SPZMOD": "SPZMOD",
    "HF": "HF",
    # GGA
    "PBE": "PBE",
    "PBESOL": "PBESOL",
    "RPBE": "RPBE",
    "PW91": "PW91",
    "BP86": "BP86",
    "BLYP": "BLYP",
    # meta-GGA
    "R2SCAN": "R2SCAN",
    "SCAN": "SCAN",
    "TPSS": "TPSS",
    "M06L": "M06L",
    "TASK": "TASK",
    "R2SCAN01": [645, 642],
    "REVTPSS": [212, 241],
    "M11L": [226, 75],
    "MN12L": [227, 74],
    # Global hybrids
    "B3LYP": "B3LYP",
    "B3LYP5": "B3LYP5",
    "PBE0": "PBE0",
    "TPSSh": "TPSSh",
    "TPSS0": "TPSS0",
    "SCAN0": "SCAN0",
    "R2SCANh": "R2SCANh",
    "R2SCAN0": "R2SCAN0",
    "R2SCAN50": "R2SCAN50",
    # Range-separated hybrids
    "CAM-B3LYP": "CAM-B3LYP",
    "LC-BLYP": "LC-BLYP",
    "wB97": "wB97",
    "wB97X": "wB97X",
    "wB97X-D": "wB97X-D",
    "wB97X-D3": "wB97X-D3",
    "LC-wPBE": [478],
    "CAM-QTP01": [482],
    "HSE06": [428],
    # With VV10 or rVV10 nonlocal correlation
    "VV10": "VV10",
    "rVV10": "rVV10",
    "SCAN-VV10": "SCAN-VV10",
    "SCAN-rVV10": "SCAN-rVV10",
    "R2SCAN-rVV10": "R2SCAN-rVV10",
    "B97M-V": "B97M-V",
    "B97M-rV": "B97M-rV",
    "wB97X-V": "wB97X-V",
    "wB97X-rV": "wB97X-rV",
    "wB97M-V": "wB97M-V",
    "wB97M-rV": "wB97M-rV",
    # Machine-learned
    "Skala-1.1": "skala-1.1",
}

# The same functionals in PySCF (LibXC IDs), for the PySCF check. PySCF has no rVV10 and no Skala.
PYSCF_XC_FUNCTIONALS = {
    "LDA": "1,7",
    "SVWN5": "1,7",
    "SPZ": "1,9",
    "SPZMOD": "1,10",
    "SPW": "1,12",
    "SPWMOD": "1,13",
    "PBE": "101,130",
    "PBESOL": "116,133",
    "RPBE": "117,130",
    "PW91": "109,134",
    "BP86": "106,132",
    "BLYP": "106,131",
    "R2SCAN": "497,498",
    "SCAN": "263,267",
    "TPSS": "202,231",
    "M06L": "203,233",
    "TASK": "707,7",
    "R2SCAN01": "645,642",
    "REVTPSS": "212,241",
    "M11L": "226,75",
    "MN12L": "227,74",
    "B3LYP": "B3LYP",
    "B3LYP5": "475",
    "PBE0": "PBE0",
    "TPSSh": "457",
    "TPSS0": "396",
    "SCAN0": "264,267",
    "R2SCANh": "659",
    "R2SCAN0": "660",
    "R2SCAN50": "661",
    "CAM-B3LYP": "433",
    "LC-BLYP": "400",
    "wB97": "463",
    "wB97X": "464",
    "wB97X-D": "471",
    "wB97X-D3": "399",
    "LC-wPBE": "478",
    "CAM-QTP01": "482",
    "HSE06": "428",
    "VV10": "255",
    "SCAN-VV10": "263,584",
    "B97M-V": "254",
    "wB97X-V": "466",
    "wB97M-V": "531",
}

BASIS_SETS = ["sto-3g", "sto-6g", "3-21G", "4-31G", "6-31G", "6-31+G", "6-31++G", "cc-pvDZ", "def2-SVP", "def2-TZVP"]

# Order of the example molecules offered in the molecule picker ("Custom" means paste or upload).
EXAMPLE_MOLECULE_CHOICES = ['Water', 'Acetone', 'Tetrahydrofuran', 'Pyrrole', 'Dimethyl Ether', 'Benzene', 'Carbon Dioxide', 'Hydrogen Peroxide', 'Formic Acid', 'Hydrogen Sulfide', 'Methane', 'AgCl', 'Cd dimer', *OPEN_SHELL_MOLECULES, 'Custom']

# Teaching notes for the Home page: (family, rung on Jacob's ladder, one-line description).
FUNCTIONAL_INFO = {
    "LDA": ("LDA", 1, "Local density approximation: Slater exchange with VWN correlation, from the uniform electron gas."),
    "SPW": ("LDA", 1, "Slater exchange with Perdew–Wang 1992 correlation."),
    "SPWMOD": ("LDA", 1, "SPW with more digits in the correlation parameters, the form PBE is built on."),
    "SPZ": ("LDA", 1, "Slater exchange with Perdew–Zunger 1981 correlation."),
    "SPZMOD": ("LDA", 1, "SPZ with parameters adjusted so that its two density regimes join smoothly."),
    "HF": ("Hartree–Fock", 0, "Exact (non-local) exchange and no correlation: the mean-field reference that DFT improves on."),
    "PBE": ("GGA", 2, "Perdew–Burke–Ernzerhof: a non-empirical GGA and a common default for molecules and solids."),
    "PBESOL": ("GGA", 2, "PBE revised for solids and surfaces (better lattice constants than PBE)."),
    "RPBE": ("GGA", 2, "Revised PBE by Hammer, Hansen and Nørskov, often used for adsorption energies."),
    "PW91": ("GGA", 2, "Perdew–Wang 1991, the GGA that preceded PBE."),
    "BP86": ("GGA", 2, "Becke 88 exchange with Perdew 86 correlation; popular for transition-metal chemistry."),
    "BLYP": ("GGA", 2, "Becke 88 exchange with Lee–Yang–Parr correlation."),
    "R2SCAN": ("meta-GGA", 3, "Regularized-restored SCAN: a non-empirical meta-GGA that satisfies many exact constraints and converges smoothly."),
    "SCAN": ("meta-GGA", 3, "Strongly constrained and appropriately normed meta-GGA; r²SCAN is its smoother successor, so SCAN needs finer grids."),
    "TPSS": ("meta-GGA", 3, "Tao–Perdew–Staroverov–Scuseria non-empirical meta-GGA."),
    "M06L": ("meta-GGA", 3, "Minnesota local meta-GGA by Zhao and Truhlar, fitted to main-group and transition-metal data."),
    "TASK": ("meta-GGA", 3, "Meta-GGA exchange by Aschebrock and Kümmel, designed to improve band gaps; here with LDA correlation."),
    "R2SCAN01": ("meta-GGA", 3, "r²SCAN with a stronger regularization (η = 0.01), for difficult convergence."),
    "REVTPSS": ("meta-GGA", 3, "Revised TPSS: better lattice constants than TPSS."),
    "M11L": ("meta-GGA", 3, "Minnesota 2011 local functional, with different exchange at short and long range."),
    "MN12L": ("meta-GGA", 3, "Minnesota 2012 local functional, with exchange and correlation fitted together."),
    "B3LYP": ("Hybrid", 4, "Three-parameter hybrid with 20% exact exchange; a classic for organic molecules."),
    "B3LYP5": ("Hybrid", 4, "B3LYP with VWN5 instead of VWN-RPA local correlation, the form some other codes call B3LYP."),
    "PBE0": ("Hybrid", 4, "PBE with 25% exact exchange: a non-empirical hybrid."),
    "TPSSh": ("Hybrid", 4, "TPSS with 10% exact exchange; often used for transition-metal complexes."),
    "TPSS0": ("Hybrid", 4, "TPSS with 25% exact exchange."),
    "SCAN0": ("Hybrid", 4, "SCAN with 25% exact exchange."),
    "R2SCANh": ("Hybrid", 4, "r²SCAN with 10% exact exchange."),
    "R2SCAN0": ("Hybrid", 4, "r²SCAN with 25% exact exchange."),
    "R2SCAN50": ("Hybrid", 4, "r²SCAN with 50% exact exchange."),
    "CAM-B3LYP": ("RS hybrid", 4, "B3LYP with 19% exact exchange at short and 65% at long range; popular for charge-transfer and excited states."),
    "LC-BLYP": ("RS hybrid", 4, "BLYP with full exact exchange at long range and none at short range."),
    "wB97": ("RS hybrid", 4, "Head-Gordon's ωB97: fitted B97 form with full exact exchange at long range and none at short range."),
    "wB97X": ("RS hybrid", 4, "ωB97 with 16% exact exchange at short range as well, rising to 100% at long range."),
    "wB97X-D": ("RS hybrid", 4, "ωB97X refitted (22% to 100% exact exchange) together with its own dispersion correction, which is not included here."),
    "wB97X-D3": ("RS hybrid", 4, "ωB97X refitted (20% to 100% exact exchange) together with D3(0): switch on D3 dispersion to get the full functional."),
    "LC-wPBE": ("RS hybrid", 4, "Long-range corrected PBE (LC-ωPBE): full exact exchange at long range and none at short range."),
    "CAM-QTP01": ("RS hybrid", 4, "CAM-B3LYP form with 23% to 100% exact exchange, tuned so that orbital energies match ionization energies."),
    "HSE06": ("RS hybrid", 4, "Screened hybrid: PBE with 25% exact exchange at short range only; a standard for band gaps of solids."),
    "VV10": ("GGA + VV10", 2, "rPW86 exchange and PBE correlation with VV10 nonlocal correlation, which describes London dispersion."),
    "rVV10": ("GGA + rVV10", 2, "VV10 with the revised kernel (rVV10)."),
    "SCAN-VV10": ("meta-GGA + VV10", 3, "SCAN with VV10 nonlocal correlation for dispersion."),
    "SCAN-rVV10": ("meta-GGA + rVV10", 3, "SCAN with rVV10 nonlocal correlation for dispersion."),
    "R2SCAN-rVV10": ("meta-GGA + rVV10", 3, "r²SCAN with rVV10 nonlocal correlation for dispersion."),
    "B97M-V": ("meta-GGA + VV10", 3, "Combinatorially optimized B97 meta-GGA with VV10: among the most accurate functionals without exact exchange."),
    "B97M-rV": ("meta-GGA + rVV10", 3, "B97M-V with the rVV10 kernel."),
    "wB97X-V": ("RS hybrid + VV10", 4, "ωB97X form (17% to 100% exact exchange) refitted with VV10 nonlocal correlation."),
    "wB97X-rV": ("RS hybrid + rVV10", 4, "ωB97X-V with the rVV10 kernel."),
    "wB97M-V": ("RS hybrid + VV10", 4, "Meta-GGA range-separated hybrid (15% to 100% exact exchange) with VV10: one of the most accurate hybrids for molecules."),
    "wB97M-rV": ("RS hybrid + rVV10", 4, "ωB97M-V with the rVV10 kernel."),
    "Skala-1.1": ("Machine-learned", 3, "Microsoft's neural-network functional: meta-GGA ingredients combined nonlocally. The first run downloads its "
                                        "model (11 MB) from Hugging Face."),
}


def has_exact_exchange(functional):
    """Hartree–Fock and every hybrid."""
    return FUNCTIONAL_INFO[functional][1] in (0, 4)


def has_nonlocal_correlation(functional):
    """Functionals with VV10 or rVV10, which already describe dispersion (so D3 would count it twice)."""
    return "VV10" in FUNCTIONAL_INFO[functional][0]


# Forces also differentiate the integration grid, which moves with the atoms, for these: SCAN varies so sharply
# near the nuclei that leaving it out makes the forces on heavy atoms wrong by about 0.05 Ha/Bohr (water, grid 3).
GRID_RESPONSE_FUNCTIONALS = ("SCAN", "SCAN0", "SCAN-VV10", "SCAN-rVV10")

# PyFock's own defaults: exact exchange is density-fitted too and needs the larger set (made for J and K).
DEFAULT_AUXBASIS_SETS = ("def2-universal-jfit", "def2-universal-jkfit")


def default_auxbasis(functional):
    return DEFAULT_AUXBASIS_SETS[has_exact_exchange(functional)]


BASIS_INFO = {
    "sto-3g": "Minimal basis: one function per occupied atomic orbital, each a fit of 3 Gaussians. Fast but qualitative.",
    "sto-6g": "Minimal basis with 6 Gaussians per function: better shapes, same size as STO-3G.",
    "3-21G": "Small split-valence (double-ζ) basis: valence orbitals get two functions of different size.",
    "4-31G": "Split-valence double-ζ basis with larger core contractions than 3-21G.",
    "6-31G": "Widely used Pople split-valence double-ζ basis, without polarization functions.",
    "6-31+G": "6-31G plus diffuse functions on heavy atoms, for anions, lone pairs and weak interactions.",
    "6-31++G": "6-31G plus diffuse functions on heavy atoms and on hydrogen.",
    "cc-pvDZ": "Dunning's correlation-consistent double-ζ basis with polarization functions.",
    "def2-SVP": "Ahlrichs split-valence with polarization; effective core potentials replace inner electrons beyond Kr.",
    "def2-TZVP": "Ahlrichs triple-ζ valence with polarization: close to production quality, and larger.",
}


# Damping functions for which simple-dftd3 (the package PyFock's D3 correction uses) has parameters
# for each functional, checked against dftd3 1.7.0. Functionals not listed have none, or already describe
# dispersion with VV10. (dftd3's Becke-Johnson sets named wb97x, b97m and wb97m belong to refitted
# functionals, not to the ones here.)
D3_DAMPING = {
    "HF": ("d3bj", "d3zero"), "PBE": ("d3bj", "d3zero"), "PBESOL": ("d3bj", "d3zero"),
    "RPBE": ("d3bj", "d3zero"), "PW91": ("d3bj",), "BP86": ("d3bj", "d3zero"), "BLYP": ("d3bj", "d3zero"),
    "R2SCAN": ("d3bj",), "SCAN": ("d3bj", "d3zero"), "TPSS": ("d3bj", "d3zero"), "M06L": ("d3zero",),
    "REVTPSS": ("d3bj", "d3zero"), "M11L": ("d3zero",), "MN12L": ("d3bj",),
    "B3LYP": ("d3bj", "d3zero"), "B3LYP5": ("d3bj", "d3zero"), "PBE0": ("d3bj", "d3zero"),
    "TPSSh": ("d3bj", "d3zero"), "TPSS0": ("d3bj", "d3zero"),
    "R2SCANh": ("d3bj",), "R2SCAN0": ("d3bj",), "R2SCAN50": ("d3bj",),
    "CAM-B3LYP": ("d3bj", "d3zero"), "wB97X-D3": ("d3zero",), "LC-wPBE": ("d3bj", "d3zero"), "HSE06": ("d3bj", "d3zero"),
    "Skala-1.1": ("d3bj",),
}
D3_METHODS = {"wB97X-D3": "wb97x"}  # dftd3's name where it is not simply the functional's


def d3_method(functional):
    """The functional's name in dftd3's parameter tables (which ignore case and hyphens)."""
    return D3_METHODS.get(functional, functional.lower())


D3_DAMPING_LABELS = {"d3bj": "Becke–Johnson, D3(BJ)", "d3zero": "zero damping, D3(0)"}

# Frozen-density embedding and subsystem DFT
EMBEDDING_EXAMPLES = {
    "Water dimer": """6
Water dimer (hydrogen bonded)
O   -1.551007   0.114520   0.000000
H   -1.934259   0.988994   0.000000
H   -0.599677   0.040712   0.000000
O    1.350625  -0.111469   0.000000
H    1.680398  -0.373741  -0.758561
H    1.680398  -0.373741   0.758561""",
    "Water trimer": """9
Water trimer (from a 20-molecule cluster)
O      0.128589     0.700333    -0.789089
H      0.383289     0.721333    -1.756289
H     -0.571511     0.000333    -0.645089
O      2.239389     0.955333     0.701911
H      1.895389     0.787333     1.625911
H      1.471189     1.136333     0.087911
O     -1.518111    -1.326667     0.092911
H     -1.596511    -1.894667     0.911911
H     -2.431711    -1.079667    -0.230089""",
    "Water tetramer": """12
Water tetramer (from a 20-molecule cluster)
O     -0.160400     0.271417     0.096008
H      0.094300     0.292417    -0.871192
H     -0.860500    -0.428583     0.240008
O      1.950400     0.526417     1.587008
H      1.606400     0.358417     2.511008
H      1.182200     0.707417     0.973008
O     -1.807100    -1.755583     0.978008
H     -1.885500    -2.323583     1.797008
H     -2.720700    -1.508583     0.655008
O      0.673900     1.006417    -2.475692
H      0.362800     1.488417    -3.294592
H      1.564200     1.365417    -2.195592""",
    "Water hexamer": """18
Water hexamer (from a 20-molecule cluster)
O     -0.451833     0.788344     0.605483
H     -0.197133     0.809344    -0.361717
H     -1.151933     0.088344     0.749483
O      1.658967     1.043344     2.096483
H      1.314967     0.875344     3.020483
H      0.890767     1.224344     1.482483
O     -2.098533    -1.238656     1.487483
H     -2.176933    -1.806656     2.306483
H     -3.012133    -0.991656     1.164483
O      0.382467     1.523344    -1.966217
H      0.071367     2.005344    -2.785117
H      1.272767     1.882344    -1.686117
O      1.488267    -1.393656     1.021483
H      1.003467    -2.251856     0.852483
H      0.825867    -0.667656     1.203483
O      0.222267    -0.963656    -2.961917
H      0.363167    -0.088656    -2.499517
H     -0.405833    -0.837656    -3.729717""",
}

# Functionals PyFock's FDE and sDFT support: the native LDA, GGA, meta-GGA and global hybrid ones. They have no
# range-separated hybrids, no VV10 or rVV10, and nothing that needs pylibxc.
EMBEDDING_FUNCTIONALS = [name for name, value in XC_FUNCTIONALS.items()
                         if isinstance(value, str) and FUNCTIONAL_INFO[name][0] in ("LDA", "GGA", "meta-GGA", "Hybrid")]

# Kinetic-energy functionals for the non-additive kinetic term (names PyFock's XC.kinetic accepts).
KINETIC_FUNCTIONALS = {
    "LC94": "PW91k (Lembarki–Chermette): the usual choice for embedding",
    "TF": "Thomas–Fermi (local, the simplest)",
    "TFVW": "Thomas–Fermi + full von Weizsäcker",
    "GE2": "Second-order gradient expansion (TF + 1/9 vW)",
    "APBEK": "APBE kinetic (PBE form)",
    "REVAPBEK": "revAPBE kinetic (PBE form)",
    "TW02": "Tran–Wesolowski 2002 (PBE form)",
    "LLP": "Lee–Lee–Parr (B88 form)",
    "THAKKAR": "Thakkar 1992",
    "LKT": "Luo–Karasiev–Trickey",
    "PG1": "Constantin et al. Pauli–Gaussian",
    "VW": "von Weizsäcker only (exact for one orbital)",
}
