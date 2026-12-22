"""Tension chord model constitutive law."""
# TODO: add the steel law in compression?
# TODO: verificare la fddefinizione ftd e epsud, che non l'avevo comrpesa bene.

from __future__ import annotations  # To have clean hints of ArrayLike in docs

import typing as t

import numpy as np
from numpy.typing import ArrayLike

from ...core.base import ConstitutiveLaw


class TensionChordModel(ConstitutiveLaw):
    """Class for Tension Chord Model Constitutive Law."""

    __materials__: t.Tuple[str] = ('rebars',)

    def __init__(
        self,
        Es: float,
        fyd: float,
        ftd: float,
        epsud: float,
        epsuk: float,
        D: float,
        rho: float,
        Ec: float,
        fctk: float,
        Tau1: t.Optional[float] = None,
        Tau2: t.Optional[float] = None,
        Lambda: float = 0.67,
        name: t.Optional[str] = None,
    ) -> None:
        """Initialize the Tension Chord Model.

        Keyword Arguments:
            Es (float): The Young modulus of the rebar.
            fyd (float): The yield stress of the rebar.
            ftd (float): The ultimate stress of the rebar.
            epsud (float): The ultimate strain of the rebar.
            D (float): The diameter of the rebar.
            rho (float): The RebarArea_Over_TotalArea Ratio.
            Ec (float): The Young modulus of the concrete.
            fctk (float): The ultimate tensile stress of the concrete.
            Tau1 (float, optional): The shear stress before yield.
                Default to 2*fctk.
            Tau2 (float, optional): The shear stress after yield.
                Default to 1*fctk.
            Lambda (float, optional): The CrackSpacing_Over_MaximumCrackSpacing Ratio.
                Default to 0.67.
            name (str, optional): A descriptive name for the constitutive law.
        """
        super().__init__(name=name, base_name='TensionChordModel')
        if (
            Es <= 0
            or fyd <= 0
            or ftd <= 0
            or D <= 0
            or Ec <= 0
            or fctk <= 0
        ):
            raise ValueError(
                'Material properties and rebar diameter must be positive.'
            )
        eps_sy = fyd / Es
        if ftd <= fyd or epsud <= eps_sy:
            raise ValueError(
                'Ultimate reinforcement stress and strain must exceed yield values.'
            )
        if not 0 < rho < 1:
            raise ValueError(
                'Reinforcement ratio rho must be between 0 and 1.'
            )
        if (Tau1 is not None and Tau1 <= 0) or (
            Tau2 is not None and Tau2 <= 0
        ):
            raise ValueError(
                'Bond shear stresses Tau1 and Tau2 must be greater than zero.'
            )
        if not 0 < Lambda <= 1:
            raise ValueError('Lambda must be greater than 0 and at most 1.')
        self._Es = Es
        self._fyd = fyd
        self._ftd = ftd
        self._D = D
        self._rho = rho
        self._Ec = Ec
        self._fctk = fctk
        self._Tau1 = 2 * fctk if Tau1 is None else Tau1
        self._Tau2 = 1 * fctk if Tau2 is None else Tau2
        self._Lambda = Lambda
        self._eps_sy = eps_sy

        MaximumCrackSpacing = (
            self._D
            * self._fctk
            * (1 - self._rho)
            / (2 * self._Tau1 * self._rho)
        )
        CrackSpacing = self._Lambda * MaximumCrackSpacing
        self._CrackSpacing = CrackSpacing

        # Calculating additional parameters of the model
        AreaSteel = self._D**2 * np.pi / 4
        AreaTotal = AreaSteel / self._rho
        AreaConcrete = (1 - self._rho) * AreaTotal
        Slope1 = self._D * self._Tau1 * np.pi
        Slope2 = self._D * self._Tau2 * np.pi
        PostYieldModulus = (ftd - fyd) / (epsuk - self._eps_sy)
        MaximumSteelStress=fyd+PostYieldModulus*(epsud-eps_sy)
        F_total_at_failure = AreaSteel * MaximumSteelStress
        F_total_bonded = (
            fctk
            * (Es * AreaSteel + Ec * AreaConcrete)
            / Ec
            * self._Lambda
        )
        F_total_when_steel_starts_yielding = fyd * AreaSteel
        F_total_when_the_entire_section_is_yielded = (
            F_total_when_steel_starts_yielding
            + Slope2 * CrackSpacing / 2
        )
        if F_total_bonded > F_total_when_steel_starts_yielding:
            raise ValueError(
                'Steel yields before the first crack; '
                'this case is not implemented yet.'
            )

        # Calculating the curve.
        # TODO: put this into an auxiliary function?
        # TODO: let the user change the number of points of the curve?
        F_Curve = np.linspace(0, F_total_at_failure, 1000)
        Strain_Curve = np.empty_like(F_Curve)
        for index, F_total in enumerate(F_Curve):
            F_steel_bonded = (
                F_total
                * (Es * AreaSteel)
                / (Es * AreaSteel + Ec * AreaConcrete)
            )
            F_concrete_bonded = (
                F_total
                * (Ec * AreaConcrete)
                / (Es * AreaSteel + Ec * AreaConcrete)
            )
            if F_total <= F_total_bonded:
                X2 = 0
                F2 = F_total
                X3 = F_concrete_bonded / Slope1
                F3 = F_steel_bonded
            elif F_total <= F_total_when_steel_starts_yielding:
                X2 = 0
                F2 = F_total
                X3 = CrackSpacing / 2
                F3 = F_total - AreaConcrete * fctk * self._Lambda
            elif (F_total<= F_total_when_the_entire_section_is_yielded):
                X2 = (
                    F_total - F_total_when_steel_starts_yielding
                ) / Slope2
                F2 = F_total_when_steel_starts_yielding
                X3 = CrackSpacing / 2
                F3 = F2 - Slope1 * (CrackSpacing / 2 - X2)
            else:
                X2 = CrackSpacing / 2
                F2 = F_total - Slope2 * CrackSpacing / 2
                X3 = CrackSpacing / 2
                F3 = F2

            x_points = np.array(
                [
                    0,
                    X2,
                    X3,
                    CrackSpacing - X3,
                    CrackSpacing - X2,
                    CrackSpacing,
                ]
            )
            force_points = np.array(
                [F_total, F2, F3, F3, F2, F_total]
            )
            stress_points = force_points / AreaSteel
            strain_points = np.where(
                stress_points <= fyd,
                stress_points / Es,
                self._eps_sy + (stress_points - fyd) / PostYieldModulus,
            )
            segment_lengths = np.diff(x_points)
            segment_strains = (strain_points[:-1] + strain_points[1:]) / 2
            Strain_Curve[index] = (
                np.dot(segment_lengths, segment_strains) / CrackSpacing
            )

        self._SectionForceCurve = F_Curve
        self._SectionStrainCurve = Strain_Curve
        self._SectionStressCurve = F_Curve / AreaSteel

        self._SectionTangentCurve = np.gradient(
            self._SectionStressCurve, self._SectionStrainCurve
        )

    def get_stress(
        self, eps: t.Union[float, ArrayLike]
    ) -> t.Union[float, ArrayLike]:
        """Return the stress given strain."""
        eps = np.asarray(eps)
        return np.interp(
            eps,
            self._SectionStrainCurve,
            self._SectionStressCurve,
            left=0,
            right=0,
        )

    def get_tangent(
        self, eps: t.Union[float, ArrayLike]
    ) -> t.Union[float, ArrayLike]:
        """Return the tangent for given strain."""
        return np.interp(
            eps,
            self._SectionStrainCurve,
            self._SectionTangentCurve,
            left=0,
            right=0,
        )

    def get_ultimate_strain(
        self
    ) -> t.Tuple[float, float]:
        """Return the tensile ultimate strain."""
        # For the TCM we intend only the tensile part.
        return float(self._SectionStrainCurve[-1])
