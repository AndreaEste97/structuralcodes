"""Example code for creating and using a TCM constitutive law."""

import matplotlib.pyplot as plt
import numpy as np
from shapely import Polygon

from structuralcodes import set_design_code
from structuralcodes.geometry import SurfaceGeometry, add_reinforcement
from structuralcodes.materials.concrete import create_concrete
from structuralcodes.materials.constitutive_laws import (
    TensionChordModel,
    UserDefined,
)
from structuralcodes.materials.reinforcement import create_reinforcement
from structuralcodes.sections import BeamSection

# -----------------------------------------------------------------------------
# ----- The first part of this example is similar to quickstart_example.py ----
# -----------------------------------------------------------------------------

# Set the active design code
set_design_code('ec2_2004')

# Create a concrete and a reinforcement
fck = 45
fyk = 500
ftk = 600
Es = 200000
epsuk = 0.07

# These factory functions create concrete and reinforcement materials according
# to the globally set design code
concrete = create_concrete(fck=fck)
reinforcement = create_reinforcement(
    fyk=fyk, Es=Es, ftk=ftk, epsuk=epsuk, gamma_s=1
)

# Create a rectangular geometry
width = 250
height = 500
polygon = Polygon(
    [
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ]
)  # We leverage shapely to create geometries
geometry = SurfaceGeometry(
    poly=polygon, material=concrete
)  # A SurfaceGeometry is a shapely Polygon with an assigned material

# Add reinforcement
diameter_reinf = 25
cover = 50

geometry = add_reinforcement(
    geometry,
    (
        -width / 2 + cover + diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)  # The add_reinforcement function returns a CompoundGeometry
geometry = add_reinforcement(
    geometry,
    (
        width / 2 - cover - diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    reinforcement,
)
geometry = add_reinforcement(
    geometry,
    (
        -width / 2 + cover + diameter_reinf / 2,
        -(-height / 2 + cover + diameter_reinf / 2),
    ),
    diameter_reinf,
    reinforcement,
)  # The add_reinforcement function returns a CompoundGeometry
geometry = add_reinforcement(
    geometry,
    (
        width / 2 - cover - diameter_reinf / 2,
        -(-height / 2 + cover + diameter_reinf / 2),
    ),
    diameter_reinf,
    reinforcement,
)

# Create section
section = BeamSection(geometry)

# Evaluate the tension response of the section in a strain array
# (will be plotted later in the TCM section for comparison)
# note: strain array is denser in the linear elastic trait
Strain_Array = np.concatenate(
    (
        np.linspace(0, reinforcement.fyd() / Es * 1.5, 500),
        np.linspace(
            reinforcement.fyd() / Es * 1.5, reinforcement.epsud(), 500
        )[1:],
    )
)

Force_Array = np.array(
    [
        section.section_calculator.integrate_strain_profile((strain, 0, 0)).n
        for strain in Strain_Array
    ]
)

# -----------------------------------------------------------------------------
# ------------------------- Application of the TCM ----------------------------
# -----------------------------------------------------------------------------

# A new reinforcement will be created using the TCM.
# A new section will be created using this reinforcement.
# The tensile curve of this section and the original section will be then
# evaluated and compared in a plot.

# additional inputs required for the model
rho = (diameter_reinf * diameter_reinf * np.pi / 4 * 4) / (width * height)
Tau1 = 1  # optional
Tau2 = 0.5  # optional
Lambda = 0.67  # optional
fctk = 3

# Initialise the Tension Chord Model
constitutive_law = TensionChordModel(
    Es=reinforcement.Es,
    fyd=reinforcement.fyd(),
    ftd=reinforcement.ftd(),
    epsud=reinforcement.epsud(),
    epsuk=reinforcement.epsuk,
    D=diameter_reinf,
    rho=rho,
    Ec=concrete.Ecm,
    fctk=fctk,
    Tau1=Tau1,
    Tau2=Tau2,
    Lambda=Lambda,
)

# Create a TCM constitutive law (strain array is denser in the "linear" region)
TCM_Strain_Law = np.concatenate(
    (
        np.linspace(0, reinforcement.fyd() / Es * 1.5, 500),
        np.linspace(
            reinforcement.fyd() / Es * 1.5,
            constitutive_law.get_ultimate_strain(),
            500,
        )[1:],
    )
)
TCM_Stress_Law = constitutive_law.get_stress(TCM_Strain_Law)
TCM_reinforcement_law = UserDefined(
    x=TCM_Strain_Law,
    y=TCM_Stress_Law,
    flag=0,
)

# create a reinforcement with this consitutive law associated
TCM_reinforcement = create_reinforcement(
    fyk=fyk,
    Es=Es,
    ftk=ftk,
    epsuk=epsuk,
    gamma_s=1,
    constitutive_law=TCM_reinforcement_law,
)

# Recreate the same section as before, using the new factored reinforcement
Polygon_TCM = Polygon(
    [
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ]
)  # We leverage shapely to create geometries
Geometry_TCM = SurfaceGeometry(
    poly=Polygon_TCM, material=concrete
)  # A SurfaceGeometry is a shapely Polygon with an assigned material
Geometry_TCM = add_reinforcement(
    Geometry_TCM,
    (
        -width / 2 + cover + diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    TCM_reinforcement,
)  # The add_reinforcement function returns a CompoundGeometry
Geometry_TCM = add_reinforcement(
    Geometry_TCM,
    (
        width / 2 - cover - diameter_reinf / 2,
        -height / 2 + cover + diameter_reinf / 2,
    ),
    diameter_reinf,
    TCM_reinforcement,
)
Geometry_TCM = add_reinforcement(
    Geometry_TCM,
    (
        -width / 2 + cover + diameter_reinf / 2,
        -(-height / 2 + cover + diameter_reinf / 2),
    ),
    diameter_reinf,
    TCM_reinforcement,
)
Geometry_TCM = add_reinforcement(
    Geometry_TCM,
    (
        width / 2 - cover - diameter_reinf / 2,
        -(-height / 2 + cover + diameter_reinf / 2),
    ),
    diameter_reinf,
    TCM_reinforcement,
)
Section_TCM = BeamSection(Geometry_TCM)

# Evaluate the tensile curve of the section
Strain_Array_TCM = TCM_Strain_Law
Force_Array_TCM = np.array(
    [
        Section_TCM.section_calculator.integrate_strain_profile(
            (strain, 0, 0)
        ).n
        for strain in Strain_Array_TCM
    ]
)

# Plot the results and compare the tensile curves of the original section and
# the TCM section
fig, ax = plt.subplots()
ax.set_title('Section response for different steel constitutive laws\n' \
    '( -> only steel is effective because in tension.)')
ax.plot(
    Strain_Array,
    Force_Array,
    marker='',
    linestyle='-',
    label='Default constitutive law (bi-linear)',
)
ax.plot(
    Strain_Array_TCM, Force_Array_TCM, marker='', linestyle='-',
    label='TCM-equivalent constitutive law'
)
ax.set_xlabel(r'Strain [-]')
ax.set_ylabel(r'Force [N]')
ax.grid()
ax.legend(loc='lower right')
fig.tight_layout()
# ax.set_xlim([0, reinforcement.fyd() / Es * 2]) #<-- zoom pre-yield region
ax.set_ylim(bottom=0)
ax.set_xlim([0, reinforcement.epsud() * 1.1])  # <-- see complete curve
plt.show()


# Some additional comments on the curve. Set "if True:" to see them.
if False:
    print('The TCM curve can be subdivided into different sections:\n' \
    'In the origin, it is tangent to the "perfectly bonded case"\n' \
    'It increases with a curved shape until the entire length is sliding\n' \
    'After that, it remains parallel to the default curve untile steel yield.\n'\
    'Then, is assumes again a curved shape until all the section is yielded.\n'\
    'From this point to the failure, it remains parallel to the default curve.')
    fig, ax = plt.subplots()
    ax.set_title('Section response for different steel constitutive laws\n' \
    '( --> only steel is effective because in tension.)')
    ax.plot(
        Strain_Array,
        Force_Array,
        marker='',
        linestyle='-',
        label='Default constitutive law (bi-linear)',
    )
    ax.plot(
        Strain_Array_TCM, Force_Array_TCM, marker='', linestyle='-',
        label='TCM-equivalent constitutive law'
    )
    ax.axhline(y=0, label='F=0', color='black')
    ax.axhline(y=67264.48603162018 * 4, label='F_total_bonded', color='black')
    ax.axhline(
        y=245436.9260617026 * 4,
        label='F_total_when_steel_starts_yielding',
        color='black',
    )
    ax.axhline(
        y=276349.8478403186 * 4,
        label='F_total_when_the_entire_section_is_yielded',
        color='black',
    )
    ax.axhline(
        y=np.max(Force_Array_TCM), label='F_total_at_failure', color='black'
    )
    ax.set_xlabel(r'Strain [-]')
    ax.set_ylabel(r'Force [N]')
    ax.grid()
    ax.legend(loc='lower right')
    fig.tight_layout()
    # ax.set_xlim([0, reinforcement.fyd() / Es * 2]) #<-- zoom pre-yield region
    ax.set_ylim(bottom=0)
    ax.set_xlim([0, reinforcement.epsud() * 1.1])  # <-- see complete curve
    plt.show()


