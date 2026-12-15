# Quantum_Gumowski_Mira 



# ======================================================================
# Quantum_Gumowski_Mira_V1.py
# ======================================================================
#
# Quantum Gumowski Mira V1
#
# Nonlinear Dynamical Reservoir
# Historical Orbit Excitation
# Local Stability and Recurrence
# Quantum Learned POVM
# Dynamic Phase Ring Distribution
# Exact Cyclic MAP
#
# Loto 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# ======================================================================
#
# OSNOVNA IDEJA
#
# Svaki od 39 brojeva dobija sopstveno dvodimenzionalno
# stanje Gumowski-Mira mape.
#
# Originalna nelinearna funkcija:
#
# f(x) = mu*x + 2*(1-mu)*x*x/(1+x*x)
#
# Originalna rekurzija:
#
# x_new = y + a*(1-b*y*y)*y + f(x)
# y_new = -x + f(x_new)
#
# Istorijski rezultati pobudjuju dinamiku orbita.
#
# Za svako poznato kolo pratim:
#
# - poziciju orbite
# - fazu orbite
# - povratak prethodnim stanjima
# - lokalno istezanje
# - sinhronizaciju susednih orbita
#
# Orbite se rasporedjuju na dinamicki fazni prsten.
#
# Iz istorijskih prelaza ucim kvantno merenje
# cetiri moguca ishoda susednih cvorova prstena.
#
# Qiskit izvrsava nauceni unitarni operator.
#
# Iz amplituda dobijam lokalne faktore zajednicke
# raspodele cele sedmorke.
#
# ======================================================================


import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import random
import re
import math
import heapq

from pathlib import Path
from itertools import combinations, count
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

TOTAL_COMBINATIONS = math.comb(
    N,
    K
)

MAX_CONSECUTIVE = 4

POSITION_QUBITS = 6
FEATURE_QUBITS = 2
MEASUREMENT_QUBITS = 2

TOTAL_QUBITS = (
    POSITION_QUBITS
    + FEATURE_QUBITS
    + MEASUREMENT_QUBITS
)

POSITION_SPACE = 1 << POSITION_QUBITS

FEATURE_SPACE = 1 << FEATURE_QUBITS

MEASUREMENT_SPACE = 1 << MEASUREMENT_QUBITS

TOTAL_SPACE = 1 << TOTAL_QUBITS

WARMUP = 2000

EXCITATION = 0.18

INPUT_RADIUS = 16.0

ESCAPE_LIMIT = 1000.0

MEASUREMENT_REGULARIZATION = 0.05

DETAILS = False

EPS = 1.0e-14


# ======================================================================
# GUMOWSKI-MIRA PARAMETRI
#
# Prva tri skupa poticu iz originalnog projekta.
#
# Cetvrti skup omogucava proveru uticaja parametra b.
#
# Original:
#
# a, b, mu = 0.009, 0.05, -0.801
# x, y = 1.0, 1.0
#
# Izbor se vrsi samo preko hronoloske validacije.
# ======================================================================

@dataclass(frozen=True)
class OrbitParameters:

    a: float
    b: float
    mu: float


ORBIT_GRID = (
    OrbitParameters(0.009, 0.050, -0.801),
    OrbitParameters(0.008, 0.050, -0.496),
    OrbitParameters(0.008, 0.050, -0.700),
    OrbitParameters(0.008, 0.065, -0.700),
)

PREDICTION_SCALES = (
    0.08,
    0.20,
    0.45,
    0.80,
    1.20,
)


@dataclass(frozen=True)
class Parameters:

    orbit: OrbitParameters
    scale: float


# ======================================================================
# STRUKTURE PODATAKA
# ======================================================================

@dataclass
class OrbitHistory:

    order: np.ndarray
    features: np.ndarray
    limited_steps: int


@dataclass
class QuantumMeasurement:

    operator: Operator
    effects: np.ndarray
    baseline: np.ndarray


@dataclass
class Distribution:

    order: np.ndarray
    log_factors: np.ndarray
    log_partition: float


@dataclass
class ModelResult:

    path: Path
    draws: np.ndarray

    parameters: Parameters

    validation: float
    test: float

    next_numbers: tuple
    next_probability: float

    distribution: Distribution
    quantum_probabilities: np.ndarray


# ======================================================================
# UCITAVANJE CSV FAJLOVA
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV fajl ne postoji: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = re.split(
                r"[,;\s]+",
                line
            )

            if len(fields) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Ocekivano je sedam brojeva."
                )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Neispravna numericka vrednost."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Duplirani brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name} | Red {line_number} "
                    f"| Broj van intervala 1-39."
                )

            rows.append(
                sorted(numbers)
            )

    draws = np.asarray(
        rows,
        dtype=np.int64
    )

    if len(draws) < 300:

        raise ValueError(
            f"{path.name} | Nedovoljno istorijskih kola."
        )

    return draws - 1


# ======================================================================
# BINARNA REPREZENTACIJA KOLA
# ======================================================================

def membership_matrix(draws):

    membership = np.zeros(
        (len(draws), N),
        dtype=np.uint8
    )

    membership[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    if not np.all(
        membership.sum(axis=1) == K
    ):

        raise RuntimeError(
            "Neispravna reprezentacija istorijskih kola."
        )

    return membership


# ======================================================================
# ORIGINALNA GUMOWSKI-MIRA FUNKCIJA
#
# f(x) = mu*x + 2*(1-mu)*x*x/(1+x*x)
# ======================================================================

def gumowski_function(
    x,
    mu
):

    return (
        mu * x
        + 2.0
        * (1.0 - mu)
        * x * x
        / (1.0 + x * x)
    )


# ======================================================================
# ANALITICKI IZVOD ORIGINALNE FUNKCIJE
#
# f'(x) =
#
# mu + 4*(1-mu)*x / (1+x*x)**2
# ======================================================================

def gumowski_derivative(
    x,
    mu
):

    return (
        mu
        + 4.0
        * (1.0 - mu)
        * x
        / (1.0 + x * x) ** 2
    )


# ======================================================================
# ORIGINALNI KORAK GUMOWSKI-MIRA MAPE
#
# x_new = y + a * (1 - b * y * y) * y + f(x)
# y = -x + f(x_new)
# x = x_new
# ======================================================================

def gumowski_step(
    x,
    y,
    parameters
):

    a = parameters.a
    b = parameters.b
    mu = parameters.mu

    x_new = (
        y
        + a
        * (1.0 - b * y * y)
        * y
        + gumowski_function(
            x,
            mu
        )
    )

    y_new = (
        -x
        + gumowski_function(
            x_new,
            mu
        )
    )

    return x_new, y_new


# ======================================================================
# LOKALNA STABILNOST
#
# Jacobian originalne mape:
#
# J11 = f'(x)
#
# J12 = 1 + a - 3*a*b*y**2
#
# J21 = -1 + f'(x_new)*J11
#
# J22 = f'(x_new)*J12
#
# Najveca singularna vrednost Jacobiana predstavlja
# lokalnu meru istezanja mape.
#
# Ovo nije procena globalnog Lyapunovljevog eksponenta.
# ======================================================================

def local_stretch(
    x,
    y,
    x_new,
    parameters
):

    a = parameters.a
    b = parameters.b
    mu = parameters.mu

    j11 = gumowski_derivative(
        x,
        mu
    )

    j12 = (
        1.0
        + a
        - 3.0 * a * b * y * y
    )

    derivative_new = gumowski_derivative(
        x_new,
        mu
    )

    j21 = (
        -1.0
        + derivative_new * j11
    )

    j22 = (
        derivative_new * j12
    )

    trace = (
        j11 * j11
        + j12 * j12
        + j21 * j21
        + j22 * j22
    )

    determinant = (
        j11 * j22
        - j12 * j21
    )

    discriminant = np.maximum(
        trace * trace
        - 4.0 * determinant * determinant,
        0.0
    )

    largest_eigenvalue = (
        0.5
        * (
            trace
            + np.sqrt(discriminant)
        )
    )

    singular_value = np.sqrt(
        np.maximum(
            largest_eigenvalue,
            EPS
        )
    )

    return np.log(
        singular_value
    )


# ======================================================================
# POCETNA ORBITA
#
# Originalni projekat koristi:
#
# x, y = 1.0, 1.0
#
# skip the first 2000 hops
#
# Inicijalno zagrevanje se izvrsava bez CSV podataka.
#
# Nijedno istorijsko kolo se ne odbacuje.
# ======================================================================

def initial_orbit(parameters):

    x = 1.0
    y = 1.0

    for _ in range(WARMUP):

        x, y = gumowski_step(
            x,
            y,
            parameters
        )

        if not (
            math.isfinite(x)
            and math.isfinite(y)
            and abs(x) < ESCAPE_LIMIT
            and abs(y) < ESCAPE_LIMIT
        ):

            raise ArithmeticError(
                "Pocetna Gumowski-Mira orbita je nestabilna."
            )

    return (
        np.full(
            N,
            x,
            dtype=np.float64
        ),
        np.full(
            N,
            y,
            dtype=np.float64
        )
    )


# ======================================================================
# ISTORIJSKO POBUDJIVANJE
#
# Originalna mapa nema spoljasnji ulaz.
#
# Za moj prediktivni model dodajem deterministicko
# pobudjivanje u zavisnosti od poznatog loto kola.
#
# drive_i = indikator(i pripada kolu) - 7/39
#
# Zbir pobudjivanja svih 39 orbita jednak je nuli.
#
# Pre sledeceg koraka ogranicavam samo ekstreman
# radijus ulaznog stanja radi numericke stabilnosti.
#
# Unutar radijusa INPUT_RADIUS koristim neizmenjenu
# pobudjenu Gumowski-Mira rekurziju.
# ======================================================================

def excited_orbit_step(
    x,
    y,
    membership,
    parameters
):

    drive = (
        membership.astype(np.float64)
        - K / N
    )

    input_x = (
        x
        + EXCITATION * drive
    )

    input_y = y.copy()

    radius = np.hypot(
        input_x,
        input_y
    )

    scale = np.minimum(
        1.0,
        INPUT_RADIUS
        / np.maximum(
            radius,
            EPS
        )
    )

    limited = int(
        np.count_nonzero(
            scale < 1.0
        )
    )

    input_x *= scale
    input_y *= scale

    new_x, new_y = gumowski_step(
        input_x,
        input_y,
        parameters
    )

    if not np.all(
        np.isfinite(new_x)
    ) or not np.all(
        np.isfinite(new_y)
    ):

        raise RuntimeError(
            "Nekonacno stanje pobudjene orbite."
        )

    if (
        np.max(np.abs(new_x)) >= ESCAPE_LIMIT
        or np.max(np.abs(new_y)) >= ESCAPE_LIMIT
    ):

        raise RuntimeError(
            "Pobudjena orbita je prekoracila granicu."
        )

    stretch = local_stretch(
        input_x,
        input_y,
        new_x,
        parameters
    )

    return (
        new_x,
        new_y,
        stretch,
        limited
    )


# ======================================================================
# POVRATAK ORBITE
#
# Za svaku orbitu posmatram udaljenost trenutnog
# stanja od njenih prethodnih stanja.
#
# Koristim vremenske udaljenosti:
#
# 1, 3, 7, 14, 28
#
# Povratak je veci kada je orbita bliza prethodnom stanju.
# ======================================================================

RECURRENCE_LAGS = (
    1,
    3,
    7,
    14,
    28
)


def orbit_recurrence(
    x,
    y,
    history_x,
    history_y,
    index
):

    recurrence = np.zeros(
        N,
        dtype=np.float64
    )

    available = 0

    for lag in RECURRENCE_LAGS:

        if index < lag:
            continue

        distance = np.hypot(
            x - history_x[index - lag],
            y - history_y[index - lag]
        )

        recurrence += (
            1.0 / (1.0 + distance)
        )

        available += 1

    if available > 0:

        recurrence /= available

    return recurrence


# ======================================================================
# KVANTNA REPREZENTACIJA SUSEDNIH ORBITA
#
# Za svako poznato kolo sortiram svih 39 orbita
# prema njihovoj trenutnoj fazi.
#
# Poslednja orbita povezana je sa prvom.
#
# Za svaki par susednih orbita konstruisem
# normalizovano dvokubitno kompleksno stanje.
#
# Komponente upotrebljavaju:
#
# - fazu prve orbite
# - fazu druge orbite
# - razliku radijusa
# - lokalnu stabilnost
# - povratak orbita
# - faznu sinhronizaciju
#
# Redosled cvorova zavisi od istorijskih podataka.
# ======================================================================

def encode_orbit_pairs(
    x,
    y,
    stretch,
    recurrence
):

    phase = np.arctan2(
        y,
        x
    )

    radius = np.hypot(
        x,
        y
    )

    order = np.argsort(
        phase,
        kind="stable"
    )

    first = order

    second = np.roll(
        order,
        -1
    )

    phase_first = phase[first]
    phase_second = phase[second]

    radius_signal = np.tanh(
        np.log1p(radius[first])
        - np.log1p(radius[second])
    )

    stability_first = np.tanh(
        stretch[first]
    )

    stability_second = np.tanh(
        stretch[second]
    )

    return_first = recurrence[first]
    return_second = recurrence[second]

    synchronization = np.cos(
        phase_first - phase_second
    )

    angle_first = (
        np.pi / 4.0
        + 0.35 * stability_first
        + 0.25 * (return_first - 0.5)
    )

    angle_second = (
        np.pi / 4.0
        + 0.35 * stability_second
        + 0.25 * (return_second - 0.5)
    )

    cos_first = np.cos(
        angle_first
    )

    sin_first = np.sin(
        angle_first
    )

    cos_second = np.cos(
        angle_second
    )

    sin_second = np.sin(
        angle_second
    )

    interaction_phase = (
        radius_signal
        + np.pi * synchronization
        + return_first
        - return_second
    )

    states = np.empty(
        (N, FEATURE_SPACE),
        dtype=np.complex128
    )

    states[:, 0] = (
        cos_first
        * cos_second
    )

    states[:, 1] = (
        cos_first
        * sin_second
        * np.exp(
            1j * phase_second
        )
    )

    states[:, 2] = (
        sin_first
        * cos_second
        * np.exp(
            1j * phase_first
        )
    )

    states[:, 3] = (
        sin_first
        * sin_second
        * np.exp(
            1j
            * (
                phase_first
                + phase_second
                + interaction_phase
            )
        )
    )

    norms = np.sum(
        np.abs(states) ** 2,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1.0e-12,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna normalizacija stanja orbita."
        )

    return (
        order,
        states
    )


# ======================================================================
# HRONOLOSKA EVOLUCIJA SVIH 39 ORBITA
#
# Stanje indeksa t koristi samo rezultate 0,...,t.
#
# Njegov cilj je kolo t+1.
#
# Poslednje stanje je namenjeno NEXT predikciji.
# ======================================================================

def build_orbit_history(
    membership,
    parameters
):

    length = len(membership)

    x, y = initial_orbit(
        parameters
    )

    history_x = np.empty(
        (length, N),
        dtype=np.float64
    )

    history_y = np.empty(
        (length, N),
        dtype=np.float64
    )

    order = np.empty(
        (length, N),
        dtype=np.int16
    )

    features = np.empty(
        (
            length,
            N,
            FEATURE_SPACE
        ),
        dtype=np.complex128
    )

    limited_steps = 0

    for index in range(length):

        (
            x,
            y,
            stretch,
            limited
        ) = excited_orbit_step(
            x,
            y,
            membership[index],
            parameters
        )

        limited_steps += limited

        history_x[index] = x
        history_y[index] = y

        recurrence = orbit_recurrence(
            x,
            y,
            history_x,
            history_y,
            index
        )

        (
            order[index],
            features[index]
        ) = encode_orbit_pairs(
            x,
            y,
            stretch,
            recurrence
        )

    return OrbitHistory(
        order=order,
        features=features,
        limited_steps=limited_steps
    )


# ======================================================================
# POZNATI ISHODI SUSEDNIH ORBITA
#
# Za svaki fazni par postoje cetiri moguca ishoda:
#
# 00 - nijedan broj nije u narednom kolu
# 01 - samo drugi broj je u narednom kolu
# 10 - samo prvi broj je u narednom kolu
# 11 - oba broja su u narednom kolu
#
# Ovi indikatori predstavljaju lokalne komponente
# raspodele kompletne sedmorke.
# ======================================================================

def observed_ring_outcomes(
    orders,
    targets
):

    ordered_targets = np.take_along_axis(
        targets,
        orders,
        axis=1
    ).astype(np.int64)

    following = np.roll(
        ordered_targets,
        -1,
        axis=1
    )

    return (
        2 * ordered_targets
        + following
    )


# ======================================================================
# HERMITESKE MATRICE
# ======================================================================

def hermitian(matrix):

    return (
        matrix
        + matrix.conj().T
    ) / 2.0


def positive_square_root(matrix):

    eigenvalues, eigenvectors = np.linalg.eigh(
        hermitian(matrix)
    )

    if np.min(eigenvalues) < -1.0e-9:

        raise RuntimeError(
            "Matrica nije pozitivno semidefinitna."
        )

    eigenvalues = np.maximum(
        eigenvalues,
        0.0
    )

    return (
        eigenvectors
        * np.sqrt(eigenvalues)[None, :]
    ) @ eigenvectors.conj().T


def inverse_positive_square_root(matrix):

    eigenvalues, eigenvectors = np.linalg.eigh(
        hermitian(matrix)
    )

    if np.min(eigenvalues) <= EPS:

        raise RuntimeError(
            "Singularna matrica kvantnog merenja."
        )

    return (
        eigenvectors
        * (
            1.0 / np.sqrt(eigenvalues)
        )[None, :]
    ) @ eigenvectors.conj().T


# ======================================================================
# UCENJE KVANTNOG MERENJA
#
# Koristim square-root POVM konstrukciju.
#
# Za svaki ishod c:
#
# R_c =
#
# srednja vrednost |psi><psi|
# pomnozena indikatorom odgovarajuceg poznatog ishoda.
#
# R = suma_c R_c
#
# E_c = R^(-1/2) R_c R^(-1/2)
#
# Vazi:
#
# E_c >= 0
# suma_c E_c = I
#
# Koristim malu regularizaciju matrica gustine
# radi stabilnosti inverzije.
#
# Svi poznati istorijski prelazi ucestvuju u ucenju.
# ======================================================================

def learn_measurement(
    history,
    membership,
    known_draws
):

    if not 2 <= known_draws <= len(membership):

        raise ValueError(
            "Neispravan broj poznatih kola."
        )

    transition_count = (
        known_draws - 1
    )

    states = history.features[
        :transition_count
    ].reshape(
        -1,
        FEATURE_SPACE
    )

    orders = history.order[
        :transition_count
    ]

    targets = membership[
        1:known_draws
    ]

    outcomes = observed_ring_outcomes(
        orders,
        targets
    ).reshape(-1)

    total = len(states)

    if len(outcomes) != total:

        raise RuntimeError(
            "Neispravno poravnanje istorijskih prelaza."
        )

    identity = np.eye(
        FEATURE_SPACE,
        dtype=np.complex128
    )

    components = np.zeros(
        (
            MEASUREMENT_SPACE,
            FEATURE_SPACE,
            FEATURE_SPACE
        ),
        dtype=np.complex128
    )

    regularization = (
        MEASUREMENT_REGULARIZATION
    )

    for outcome in range(
        MEASUREMENT_SPACE
    ):

        selected = states[
            outcomes == outcome
        ]

        if len(selected) == 0:

            raise RuntimeError(
                f"Nedostaje istorijski ishod {outcome}."
            )

        prior = (
            len(selected) / total
        )

        density = (
            selected.T
            @ selected.conj()
        ) / total

        components[outcome] = (
            (1.0 - regularization)
            * density
            +
            regularization
            * prior
            * identity
            / FEATURE_SPACE
        )

    overall = components.sum(
        axis=0
    )

    inverse_root = inverse_positive_square_root(
        overall
    )

    effects = np.empty_like(
        components
    )

    for outcome in range(
        MEASUREMENT_SPACE
    ):

        effects[outcome] = hermitian(
            inverse_root
            @ components[outcome]
            @ inverse_root
        )

    if not np.allclose(
        effects.sum(axis=0),
        identity,
        atol=1.0e-10,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Nauceno POVM merenje nije kompletno."
        )

    # --------------------------------------------------------------
    # Istorijska referentna Bornova masa.
    #
    # Koristim je za relativni doprinos svakog ishoda.
    # Tako velika zastupljenost ishoda 00 ne preuzima
    # automatski celu predikciju.
    # --------------------------------------------------------------

    empirical_density = (
        states.T
        @ states.conj()
    ) / total

    baseline = np.asarray(
        [
            np.trace(
                effects[outcome]
                @ empirical_density
            ).real

            for outcome in range(
                MEASUREMENT_SPACE
            )
        ],
        dtype=np.float64
    )

    if np.any(baseline <= 0.0):

        raise RuntimeError(
            "Nulta referentna Bornova verovatnoca."
        )

    baseline /= baseline.sum()

    operator = build_measurement_operator(
        effects
    )

    return QuantumMeasurement(
        operator=operator,
        effects=effects,
        baseline=baseline
    )


# ======================================================================
# NAIMARKOVA DILATACIJA
#
# K_c = pozitivni kvadratni koren E_c
#
# V = vertikalno spajanje cetiri K_c operatora.
#
# Dimenzija V je 16 x 4.
#
# V^dagger V = I_4
#
# Izometriju dopunjujem do unitarnog operatora
# dimenzije 16 x 16.
#
# Operator izvrsava Qiskit nad cetiri kubita.
# ======================================================================

def build_measurement_operator(
    effects
):

    roots = [

        positive_square_root(
            effects[outcome]
        )

        for outcome in range(
            MEASUREMENT_SPACE
        )
    ]

    isometry = np.vstack(
        roots
    )

    identity4 = np.eye(
        FEATURE_SPACE,
        dtype=np.complex128
    )

    if not np.allclose(
        isometry.conj().T @ isometry,
        identity4,
        atol=1.0e-10,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Neispravna kvantna izometrija."
        )

    # --------------------------------------------------------------
    # SVD daje ortonormiranu bazu ortogonalnog komplementa.
    # Prve cetiri kolone ostaju naucena izometrija.
    # --------------------------------------------------------------

    _, _, vh = np.linalg.svd(
        isometry.conj().T,
        full_matrices=True
    )

    complement = vh.conj().T[
        :,
        FEATURE_SPACE:
    ]

    unitary = np.column_stack(
        (
            isometry,
            complement
        )
    )

    identity16 = np.eye(
        FEATURE_SPACE * MEASUREMENT_SPACE,
        dtype=np.complex128
    )

    if not np.allclose(
        unitary.conj().T @ unitary,
        identity16,
        atol=1.0e-9,
        rtol=1.0e-9
    ):

        raise RuntimeError(
            "Naimarkov operator nije unitaran."
        )

    return Operator(
        unitary
    )


# ======================================================================
# QISKIT KVANTNA PREDIKCIJA
#
# 10 kubita:
#
# 0-5   : pozicija na faznom prstenu
# 6-7   : kvantna reprezentacija para orbita
# 8-9   : registar naucenog merenja
#
# Svih 39 faznih parova kodiram zajedno.
#
# Ulaz:
#
# suma_i |00> |psi_i> |i> / sqrt(39)
#
# Qiskit izvrsava nauceni unitarni operator.
#
# P(c|i) =
#
# zbir kvadrata modula izlaznih amplituda
# odgovarajuceg ishoda i fazne pozicije.
#
# Nema slucajnog uzorkovanja.
# Nema shots suma.
# ======================================================================

def quantum_probabilities(
    features,
    measurement,
    verify=False
):

    if features.shape != (
        N,
        FEATURE_SPACE
    ):

        raise ValueError(
            "Neispravna dimenzija kvantnih karakteristika."
        )

    encoded = np.zeros(
        (
            MEASUREMENT_SPACE,
            FEATURE_SPACE,
            POSITION_SPACE
        ),
        dtype=np.complex128
    )

    encoded[
        0,
        :,
        :N
    ] = (
        features.T
        / np.sqrt(N)
    )

    state = Statevector(
        encoded.reshape(-1)
    )

    output = state.evolve(
        measurement.operator,
        qargs=[6, 7, 8, 9]
    )

    amplitudes = output.data.reshape(
        MEASUREMENT_SPACE,
        FEATURE_SPACE,
        POSITION_SPACE
    )

    probabilities = (
        np.abs(amplitudes[:, :, :N]) ** 2
    ).sum(
        axis=1
    ).T

    probabilities *= N

    row_mass = probabilities.sum(
        axis=1
    )

    if not np.allclose(
        row_mass,
        1.0,
        atol=1.0e-9,
        rtol=1.0e-9
    ):

        raise RuntimeError(
            "Qiskit verovatnoce parova nisu normalizovane."
        )

    probabilities /= row_mass[:, None]

    if np.any(probabilities <= 0.0):

        raise RuntimeError(
            "Nulta Bornova verovatnoca."
        )

    if not np.all(
        np.isfinite(probabilities)
    ):

        raise RuntimeError(
            "Neispravna Bornova raspodela."
        )

    if verify:

        # ----------------------------------------------------------
        # Nezavisna kontrola naucenog kvantnog merenja.
        #
        # Analiticki izraz sluzi samo za proveru.
        # Predikcija koristi izlaz Qiskit simulatora.
        # ----------------------------------------------------------

        reference = np.einsum(
            "ni,cij,nj->nc",
            features.conj(),
            measurement.effects,
            features,
            optimize=True
        ).real

        if not np.allclose(
            probabilities,
            reference,
            atol=1.0e-10,
            rtol=1.0e-9
        ):

            raise RuntimeError(
                "Qiskit amplitude nisu saglasne "
                "sa naucenim POVM merenjem."
            )

        outside_mass = float(
            np.sum(
                np.abs(
                    amplitudes[:, :, N:]
                ) ** 2
            )
        )

        if outside_mass > 1.0e-12:

            raise RuntimeError(
                "Kvantna masa van aktivnih pozicija."
            )

    return probabilities


# ======================================================================
# RELATIVNI KVANTNI FAKTORI FAZNOG PRSTENA
#
# L(i,c) = log(P_quantum(c|i) / P_reference(c))
#
# Faktor dobija veci doprinos kada trenutne amplitude
# podrzavaju ishod vise od njegove istorijske reference.
#
# Skala se bira hronoloskom validacijom.
# ======================================================================

def quantum_log_factors(
    probabilities,
    measurement
):

    factors = (
        np.log(probabilities)
        - np.log(
            measurement.baseline[None, :]
        )
    )

    return factors.reshape(
        N,
        2,
        2
    )


# ======================================================================
# ZAJEDNICKA RASPODELA SEDMORKE
#
# Za binarni izbor b_i na faznom prstenu:
#
# suma_i b_i = 7
#
# P(b) =
#
# exp(
#     suma_i L_i(b_i, b_(i+1))
# ) / Z
#
# Poslednji cvor povezan je sa prvim.
#
# L_i zavisi od Qiskit amplituda trenutnih orbita.
#
# Normalizacija obuhvata sve sedmorke.
# ======================================================================

def ring_log_partition(
    log_factors,
    degree=K
):

    factors = np.asarray(
        log_factors,
        dtype=np.float64
    )

    if factors.ndim == 3:

        factors = factors[None, :, :, :]

    batch, n, first_size, second_size = (
        factors.shape
    )

    if first_size != 2 or second_size != 2:

        raise ValueError(
            "Neispravna dimenzija faktora prstena."
        )

    if degree > n:

        raise ValueError(
            "Nedovoljno cvorova za trazeni stepen."
        )

    # --------------------------------------------------------------
    # Numericki stabilno centriranje svakog lokalnog faktora.
    # --------------------------------------------------------------

    offsets = factors.max(
        axis=(2, 3)
    )

    weights = np.exp(
        factors
        - offsets[:, :, None, None]
    )

    # --------------------------------------------------------------
    # Stanje:
    #
    # batch
    # prvi izabrani bit prstena
    # trenutni bit
    # broj do sada izabranih brojeva
    # --------------------------------------------------------------

    forward = np.zeros(
        (
            batch,
            2,
            2,
            degree + 1
        ),
        dtype=np.float64
    )

    forward[:, 0, 0, 0] = 1.0

    if degree >= 1:

        forward[:, 1, 1, 1] = 1.0

    log_scale = np.zeros(
        batch,
        dtype=np.float64
    )

    for index in range(
        n - 1
    ):

        following = np.zeros_like(
            forward
        )

        # ----------------------------------------------------------
        # Naredni cvor nije izabran.
        # ----------------------------------------------------------

        following[:, :, 0, :] = (
            forward[:, :, 0, :]
            * weights[
                :,
                index,
                0,
                0
            ][:, None, None]
            +
            forward[:, :, 1, :]
            * weights[
                :,
                index,
                1,
                0
            ][:, None, None]
        )

        # ----------------------------------------------------------
        # Naredni cvor je izabran.
        # ----------------------------------------------------------

        if degree >= 1:

            following[:, :, 1, 1:] = (
                forward[:, :, 0, :-1]
                * weights[
                    :,
                    index,
                    0,
                    1
                ][:, None, None]
                +
                forward[:, :, 1, :-1]
                * weights[
                    :,
                    index,
                    1,
                    1
                ][:, None, None]
            )

        # ----------------------------------------------------------
        # Skaliranje radi stabilnosti duge rekurzije.
        # ----------------------------------------------------------

        maximum = following.max(
            axis=(1, 2, 3)
        )

        if np.any(maximum <= 0.0):

            raise RuntimeError(
                "Nestala masa faznog prstena."
            )

        following /= maximum[
            :,
            None,
            None,
            None
        ]

        log_scale += np.log(
            maximum
        )

        forward = following

    # --------------------------------------------------------------
    # Zatvaranje prstena.
    #
    # Poslednja grana ide od poslednjeg ka prvom cvoru.
    # --------------------------------------------------------------

    closing = np.einsum(
        "bfl,blf->b",
        forward[:, :, :, degree],
        weights[:, -1, :, :],
        optimize=False
    )

    if np.any(closing <= 0.0):

        raise RuntimeError(
            "Nulta partition funkcija faznog prstena."
        )

    result = (
        np.log(closing)
        + log_scale
        + offsets.sum(axis=1)
    )

    if not np.all(
        np.isfinite(result)
    ):

        raise RuntimeError(
            "Neispravna normalizacija faznog prstena."
        )

    return result


# ======================================================================
# NLL CELE SEDMORKE
# ======================================================================

def evaluate_ring_nll(
    base_factors,
    outcomes,
    scale
):

    factors = (
        scale * base_factors
    )

    log_partition = ring_log_partition(
        factors,
        degree=K
    )

    batch = len(factors)

    flattened = factors.reshape(
        batch,
        N,
        4
    )

    selected = np.take_along_axis(
        flattened,
        outcomes[:, :, None],
        axis=2
    )[:, :, 0]

    scores = selected.sum(
        axis=1
    )

    losses = (
        log_partition
        - scores
    )

    if not np.all(
        np.isfinite(losses)
    ):

        raise RuntimeError(
            "Neispravan NLL fazne raspodele."
        )

    if np.any(losses < -1.0e-9):

        raise RuntimeError(
            "Negativna NLL vrednost."
        )

    return float(
        losses.mean()
    )


# ======================================================================
# QISKIT PREDIKCIJA HRONOLOSKOG BLOKA
#
# Za cilj t koristim stanje orbita nakon kola t-1.
#
# Parametri merenja ostaju zamrznuti tokom bloka.
# ======================================================================

def predict_block(
    history,
    membership,
    measurement,
    start,
    end
):

    if not 1 <= start < end <= len(membership):

        raise ValueError(
            "Neispravan prediktivni interval."
        )

    length = end - start

    factors = np.empty(
        (
            length,
            N,
            2,
            2
        ),
        dtype=np.float64
    )

    for position, target in enumerate(
        range(start, end)
    ):

        probabilities = quantum_probabilities(
            history.features[target - 1],
            measurement,
            verify=(position == 0)
        )

        factors[position] = quantum_log_factors(
            probabilities,
            measurement
        )

    outcomes = observed_ring_outcomes(
        history.order[
            start - 1:end - 1
        ],
        membership[
            start:end
        ]
    )

    return (
        factors,
        outcomes
    )


# ======================================================================
# HRONOLOSKA VALIDACIJA
#
# Biram:
#
# a
# b
# mu
# intenzitet kvantnih faktora
#
# Za svaki kandidat ucim zasebno POVM merenje
# samo na trening prelazima.
#
# Buduci test rezultati nisu dostupni validaciji.
# ======================================================================

def select_parameters(
    membership,
    train_end,
    validation_end
):

    best_parameters = None
    best_loss = np.inf

    for orbit_parameters in ORBIT_GRID:

        try:

            history = build_orbit_history(
                membership[:validation_end],
                orbit_parameters
            )

        except ArithmeticError:

            if DETAILS:

                print(
                    f"NESTABILAN WARMUP | {orbit_parameters}"
                )

            continue

        measurement = learn_measurement(
            history,
            membership,
            train_end
        )

        factors, outcomes = predict_block(
            history,
            membership,
            measurement,
            train_end,
            validation_end
        )

        for scale in PREDICTION_SCALES:

            loss = evaluate_ring_nll(
                factors,
                outcomes,
                scale
            )

            if DETAILS:

                print(
                    f"a {orbit_parameters.a:.4f} "
                    f"| b {orbit_parameters.b:.4f} "
                    f"| mu {orbit_parameters.mu:.4f} "
                    f"| SCALE {scale:.2f} "
                    f"| NLL {loss:.8f}"
                )

            if loss < best_loss:

                best_loss = loss

                best_parameters = Parameters(
                    orbit=orbit_parameters,
                    scale=scale
                )

        del history
        del measurement
        del factors
        del outcomes

    if best_parameters is None:

        raise RuntimeError(
            "Nije pronadjen stabilan Gumowski-Mira model."
        )

    return (
        best_parameters,
        float(best_loss)
    )


# ======================================================================
# NEZAVISNI HRONOLOSKI TEST
#
# Parametri orbita i intenzitet ostaju zamrznuti.
#
# POVM se ponovo uci na treningu i validaciji.
#
# Test kola ne ucestvuju u ucenju POVM operatora.
#
# Poznata ranija test kola mogu pobudjivati naredna stanja.
# ======================================================================

def evaluate_test(
    history,
    membership,
    validation_end,
    parameters
):

    measurement = learn_measurement(
        history,
        membership,
        validation_end
    )

    factors, outcomes = predict_block(
        history,
        membership,
        measurement,
        validation_end,
        len(membership)
    )

    return evaluate_ring_nll(
        factors,
        outcomes,
        parameters.scale
    )


# ======================================================================
# ZAVRSNO UCENJE NA CELOJ ISTORIJI
# ======================================================================

def fit_final_distribution(
    history,
    membership,
    parameters
):

    n = len(
        membership
    )

    measurement = learn_measurement(
        history,
        membership,
        n
    )

    probabilities = quantum_probabilities(
        history.features[-1],
        measurement,
        verify=True
    )

    log_factors = (
        parameters.scale
        * quantum_log_factors(
            probabilities,
            measurement
        )
    )

    log_partition = float(
        ring_log_partition(
            log_factors,
            degree=K
        )[0]
    )

    distribution = Distribution(
        order=history.order[-1].astype(
            np.int64
        ),
        log_factors=log_factors,
        log_partition=log_partition
    )

    return (
        distribution,
        probabilities
    )


# ======================================================================
# DIREKTNI SKOR I VEROVATNOCA SEDMORKE
# ======================================================================

def combination_score(
    distribution,
    numbers
):

    n = len(
        distribution.order
    )

    indices = np.asarray(
        numbers,
        dtype=np.intp
    )

    if len(indices) != K:

        raise ValueError(
            "Potrebno je sedam brojeva."
        )

    if len(np.unique(indices)) != K:

        raise ValueError(
            "Sedmorka sadrzi duplikate."
        )

    if indices.min() < 0 or indices.max() >= n:

        raise ValueError(
            "Broj van prostora modela."
        )

    membership = np.zeros(
        n,
        dtype=np.int64
    )

    membership[indices] = 1

    ordered = membership[
        distribution.order
    ]

    following = np.roll(
        ordered,
        -1
    )

    return float(
        distribution.log_factors[
            np.arange(n),
            ordered,
            following
        ].sum()
    )


def combination_probability(
    distribution,
    numbers
):

    score = combination_score(
        distribution,
        numbers
    )

    probability = math.exp(
        score
        - distribution.log_partition
    )

    if not math.isfinite(probability):

        raise RuntimeError(
            "Neispravna verovatnoca kombinacije."
        )

    if probability <= 0.0 or probability > 1.0 + 1.0e-9:

        raise RuntimeError(
            "Verovatnoca kombinacije van intervala."
        )

    return probability


# ======================================================================
# PROVERA NIZA UZASTOPNIH BROJEVA
# ======================================================================

def forbidden_run(numbers):

    values = tuple(
        sorted(
            int(value)
            for value in numbers
        )
    )

    for index in range(
        len(values) - MAX_CONSECUTIVE
    ):

        if (
            values[index + MAX_CONSECUTIVE]
            - values[index]
            == MAX_CONSECUTIVE
        ):

            return values[
                index:index + MAX_CONSECUTIVE + 1
            ]

    return None


def valid_next_numbers(
    numbers,
    n=N
):

    if len(numbers) != K:

        return False

    if len(set(numbers)) != K:

        return False

    if min(numbers) < 0 or max(numbers) >= n:

        return False

    return forbidden_run(
        numbers
    ) is None


# ======================================================================
# EXACT CYCLIC VITERBI
#
# Stanje:
#
# prvi bit prstena
# poslednji obradjeni bit
# broj izabranih brojeva
#
# Dodatno podrzavam:
#
# required_mask:
# brojevi koji moraju biti izabrani.
#
# excluded_mask:
# brojevi koji ne smeju biti izabrani.
#
# Ova ogranicenja koristi spoljasnja egzaktna pretraga.
# ======================================================================

def cyclic_viterbi(
    distribution,
    required_mask=0,
    excluded_mask=0
):

    order = distribution.order
    factors = distribution.log_factors

    n = len(order)

    if required_mask & excluded_mask:

        return None

    if required_mask.bit_count() > K:

        return None

    if n - excluded_mask.bit_count() < K:

        return None

    best_score = -np.inf
    best_path = None

    first_number = int(
        order[0]
    )

    first_mask = (
        1 << first_number
    )

    for first_bit in (
        0,
        1
    ):

        if first_bit == 0 and (
            required_mask & first_mask
        ):
            continue

        if first_bit == 1 and (
            excluded_mask & first_mask
        ):
            continue

        # (poslednji bit, broj izabranih) -> (skor, bit maska)

        states = {

            (first_bit, first_bit): (
                0.0,
                first_mask if first_bit else 0
            )
        }

        for position in range(
            1,
            n
        ):

            number = int(
                order[position]
            )

            bitmask = (
                1 << number
            )

            if required_mask & bitmask:

                allowed = (1,)

            elif excluded_mask & bitmask:

                allowed = (0,)

            else:

                allowed = (
                    0,
                    1
                )

            remaining = (
                n - position - 1
            )

            new_states = {}

            for key, value in states.items():

                previous_bit, selected = key

                previous_score, previous_path = value

                for current_bit in allowed:

                    new_selected = (
                        selected + current_bit
                    )

                    if new_selected > K:
                        continue

                    if new_selected + remaining < K:
                        continue

                    score = (
                        previous_score
                        + float(
                            factors[
                                position - 1,
                                previous_bit,
                                current_bit
                            ]
                        )
                    )

                    path = (
                        previous_path | bitmask
                        if current_bit
                        else previous_path
                    )

                    new_key = (
                        current_bit,
                        new_selected
                    )

                    existing = new_states.get(
                        new_key
                    )

                    if (
                        existing is None
                        or score > existing[0]
                    ):

                        new_states[new_key] = (
                            score,
                            path
                        )

            states = new_states

            if not states:
                break

        # ----------------------------------------------------------
        # Zatvaranje faznog prstena.
        # ----------------------------------------------------------

        for key, value in states.items():

            last_bit, selected = key

            if selected != K:
                continue

            score, path = value

            score += float(
                factors[
                    n - 1,
                    last_bit,
                    first_bit
                ]
            )

            if score > best_score:

                best_score = score
                best_path = path

    if best_path is None:

        return None

    numbers = tuple(
        number
        for number in range(n)
        if best_path & (1 << number)
    )

    if len(numbers) != K:

        raise RuntimeError(
            "Neispravna rekonstrukcija faznog prstena."
        )

    direct = combination_score(
        distribution,
        numbers
    )

    if not np.isclose(
        direct,
        best_score,
        atol=1.0e-10,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Ciklicni Viterbi i direktni skor nisu saglasni."
        )

    return (
        best_score,
        numbers
    )


# ======================================================================
# EXACT CONSTRAINED MAP
#
# Fazni redosled se razlikuje od prirodnog redosleda brojeva.
#
# Prvo pronalazim najverovatniju sedmorku na prstenu.
#
# Ako ona sadrzi pet uzastopnih brojeva,
# razlazem prostor na disjunktne podprobleme.
#
# Za zabranjeni niz:
#
# a, b, c, d, e
#
# podproblemi su:
#
# bez a
# sa a, bez b
# sa a,b, bez c
# sa a,b,c, bez d
# sa a,b,c,d, bez e
#
# Svaki dozvoljeni rezultat pripada jednom od podproblema.
#
# Prioritetni red koristi egzaktni maksimum podproblema.
#
# Prvi dozvoljeni maksimum je globalno optimalan.
# ======================================================================

def exact_constrained_map(
    distribution
):

    initial = cyclic_viterbi(
        distribution
    )

    if initial is None:

        raise RuntimeError(
            "Ne postoji pocetna MAP kombinacija."
        )

    initial_score, initial_numbers = initial

    queue = []

    serial = count()

    heapq.heappush(
        queue,
        (
            -initial_score,
            next(serial),
            0,
            0,
            initial_numbers
        )
    )

    solved_subproblems = 1

    while queue:

        (
            negative_score,
            _,
            required,
            excluded,
            numbers
        ) = heapq.heappop(
            queue
        )

        violation = forbidden_run(
            numbers
        )

        if violation is None:

            score = (
                -negative_score
            )

            probability = math.exp(
                score
                - distribution.log_partition
            )

            direct_probability = combination_probability(
                distribution,
                numbers
            )

            if not np.isclose(
                probability,
                direct_probability,
                atol=1.0e-20,
                rtol=1.0e-10
            ):

                raise RuntimeError(
                    "Pogresna MAP verovatnoca."
                )

            return (
                numbers,
                probability,
                initial_numbers,
                initial_score,
                solved_subproblems
            )

        prefix_required = required

        for number in violation:

            bit = (
                1 << int(number)
            )

            # Ako je broj vec obavezan, podproblem u kome
            # se on iskljucuje je prazan.

            if prefix_required & bit:
                continue

            child_required = prefix_required

            child_excluded = (
                excluded | bit
            )

            solution = cyclic_viterbi(
                distribution,
                required_mask=child_required,
                excluded_mask=child_excluded
            )

            solved_subproblems += 1

            if solution is not None:

                score, child_numbers = solution

                heapq.heappush(
                    queue,
                    (
                        -score,
                        next(serial),
                        child_required,
                        child_excluded,
                        child_numbers
                    )
                )

            prefix_required |= bit

    raise RuntimeError(
        "Ne postoji dozvoljena MAP kombinacija."
    )


# ======================================================================
# PROVERA ORIGINALNE MAPE I JACOBIANA
#
# Analiticki lokalni izvod proveravamo centralnom
# konacnom razlikom.
# ======================================================================

def verify_gumowski_map():

    parameters = ORBIT_GRID[0]

    x = 1.0
    y = 1.0

    xn, yn = gumowski_step(
        x,
        y,
        parameters
    )

    expected_x = (
        1.0
        + parameters.a
        * (1.0 - parameters.b)
        + 1.0
    )

    if not np.isclose(
        xn,
        expected_x,
        atol=1.0e-12
    ):

        raise RuntimeError(
            "Neispravan prvi Gumowski-Mira korak."
        )

    expected_y = (
        -1.0
        + gumowski_function(
            expected_x,
            parameters.mu
        )
    )

    if not np.isclose(
        yn,
        expected_y,
        atol=1.0e-12
    ):

        raise RuntimeError(
            "Neispravan drugi Gumowski-Mira korak."
        )

    step = 1.0e-6

    for x, y in (
        (0.3, -0.7),
        (1.5, 2.0),
        (-2.4, 0.6),
        (3.7, -1.3)
    ):

        xn, _ = gumowski_step(
            x,
            y,
            parameters
        )

        analytic = local_stretch(
            x,
            y,
            xn,
            parameters
        )

        plus_x = np.asarray(
            gumowski_step(
                x + step,
                y,
                parameters
            )
        )

        minus_x = np.asarray(
            gumowski_step(
                x - step,
                y,
                parameters
            )
        )

        plus_y = np.asarray(
            gumowski_step(
                x,
                y + step,
                parameters
            )
        )

        minus_y = np.asarray(
            gumowski_step(
                x,
                y - step,
                parameters
            )
        )

        jacobian = np.column_stack(
            (
                (plus_x - minus_x) / (2.0 * step),
                (plus_y - minus_y) / (2.0 * step)
            )
        )

        singular_values = np.linalg.svd(
            jacobian,
            compute_uv=False
        )

        numerical = math.log(
            float(singular_values[0])
        )

        if not np.isclose(
            analytic,
            numerical,
            atol=1.0e-7,
            rtol=1.0e-6
        ):

            raise RuntimeError(
                "Pogresna lokalna stabilnost orbite."
            )


# ======================================================================
# NEZAVISNA PROVERA NORMALIZACIJE I MAP DEKODERA
#
# Mali deterministicki fazni prsten od 12 cvorova.
#
# Direktna enumeracija svih sedmorki.
# ======================================================================

def verify_ring_model():

    n = 12

    order = np.asarray(
        [
            3, 8, 1, 10,
            5, 0, 7, 11,
            2, 9, 4, 6
        ],
        dtype=np.int64
    )

    indices = np.arange(
        n * 4,
        dtype=np.float64
    ).reshape(
        n,
        2,
        2
    )

    factors = (
        0.45 * np.sin(indices * 0.73)
        + 0.20 * np.cos(indices * 0.37)
    )

    # Dodatno favorizujemo niz koji krsi NEXT ogranicenje
    # radi provere ogranicene optimizacije.

    for position, number in enumerate(
        order
    ):

        if number < 7:

            factors[
                position,
                1,
                :
            ] += 3.0

    log_partition = float(
        ring_log_partition(
            factors,
            degree=K
        )[0]
    )

    distribution = Distribution(
        order=order,
        log_factors=factors,
        log_partition=log_partition
    )

    direct_mass = 0.0
    direct_maximum = -1.0
    unrestricted_maximum = -1.0

    for subset in combinations(
        range(n),
        K
    ):

        probability = combination_probability(
            distribution,
            subset
        )

        direct_mass += probability

        unrestricted_maximum = max(
            unrestricted_maximum,
            probability
        )

        if valid_next_numbers(
            subset,
            n=n
        ):

            direct_maximum = max(
                direct_maximum,
                probability
            )

    if not np.isclose(
        direct_mass,
        1.0,
        atol=1.0e-10,
        rtol=0.0
    ):

        raise RuntimeError(
            "Kontrolni fazni prsten nije normalizovan."
        )

    (
        _,
        optimized_probability,
        _,
        unrestricted_score,
        _
    ) = exact_constrained_map(
        distribution
    )

    if not np.isclose(
        optimized_probability,
        direct_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Pogresan ograniceni maksimum faznog prstena."
        )

    optimized_unrestricted = math.exp(
        unrestricted_score
        - log_partition
    )

    if not np.isclose(
        optimized_unrestricted,
        unrestricted_maximum,
        atol=1.0e-12,
        rtol=1.0e-10
    ):

        raise RuntimeError(
            "Pogresan globalni maksimum faznog prstena."
        )


# ======================================================================
# PROVERA NULTIH FAKTORA
#
# Kada su svi logaritamski faktori nula:
#
# Z = C(39,7)
#
# Koristi se samo kao matematicka kontrola.
# ======================================================================

def verify_zero_factors():

    factors = np.zeros(
        (
            N,
            2,
            2
        ),
        dtype=np.float64
    )

    calculated = float(
        ring_log_partition(
            factors
        )[0]
    )

    expected = math.log(
        TOTAL_COMBINATIONS
    )

    if not np.isclose(
        calculated,
        expected,
        atol=1.0e-11,
        rtol=0.0
    ):

        raise RuntimeError(
            "Neispravna kontrola nultih faktora."
        )


# ======================================================================
# PROVERA KVANTNOG MERENJA
#
# Deterministicki sinteticki ulaz.
#
# Ne koristi CSV podatke i ne ucestvuje
# u izboru parametara modela.
# ======================================================================

def verify_quantum_measurement():

    grid = np.arange(
        80 * N * FEATURE_SPACE,
        dtype=np.float64
    ).reshape(
        80,
        N,
        FEATURE_SPACE
    )

    features = (
        np.cos(
            grid * 0.071
        )
        + 1j
        * np.sin(
            grid * 0.137
        )
    )

    features /= np.linalg.norm(
        features,
        axis=2,
        keepdims=True
    )

    order = np.asarray(
        [
            np.roll(
                np.arange(N),
                index % N
            )
            for index in range(80)
        ],
        dtype=np.int16
    )

    membership = np.zeros(
        (80, N),
        dtype=np.uint8
    )

    base = np.asarray(
        [0, 1, 5, 12, 18, 25, 36],
        dtype=np.int64
    )

    for index in range(80):

        selected = (
            base
            + 5 * index
        ) % N

        membership[
            index,
            selected
        ] = 1

    history = OrbitHistory(
        order=order,
        features=features,
        limited_steps=0
    )

    measurement = learn_measurement(
        history,
        membership,
        80
    )

    probabilities = quantum_probabilities(
        features[-1],
        measurement,
        verify=True
    )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1.0e-10
    ):

        raise RuntimeError(
            "Neispravna kontrola Qiskit merenja."
        )


# ======================================================================
# FORMATIRANJE
# ======================================================================

def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


# ======================================================================
# JEDAN NEZAVISAN MODEL ZA JEDAN CSV
# ======================================================================

def run_model(path):

    draws = load_csv(
        path
    )

    membership = membership_matrix(
        draws
    )

    n = len(draws)

    train_end = int(
        n * TRAIN_RATIO
    )

    validation_end = int(
        n
        * (
            TRAIN_RATIO
            + VALIDATION_RATIO
        )
    )

    if not (
        2 <= train_end
        < validation_end
        < n
    ):

        raise RuntimeError(
            "Neispravna hronoloska podela."
        )

    # --------------------------------------------------------------
    # VALIDACIJA
    # --------------------------------------------------------------

    parameters, validation_loss = select_parameters(
        membership,
        train_end,
        validation_end
    )

    # --------------------------------------------------------------
    # Evolucija cele istorije izabranim parametrima.
    #
    # Svako stanje zavisi samo od prethodnih poznatih kola.
    # --------------------------------------------------------------

    history = build_orbit_history(
        membership,
        parameters.orbit
    )

    # --------------------------------------------------------------
    # NEZAVISNI TEST
    # --------------------------------------------------------------

    test_loss = evaluate_test(
        history,
        membership,
        validation_end,
        parameters
    )

    # --------------------------------------------------------------
    # ZAVRSNO KVANTNO UCENJE
    # --------------------------------------------------------------

    distribution, probabilities = (
        fit_final_distribution(
            history,
            membership,
            parameters
        )
    )

    # --------------------------------------------------------------
    # Provera da li fazne orbite zaista uticu
    # na prediktivne faktore.
    # --------------------------------------------------------------

    factor_spread = float(
        np.max(
            np.ptp(
                distribution.log_factors,
                axis=0
            )
        )
    )

    if factor_spread <= EPS:

        raise RuntimeError(
            "Degenerisana kvantna raspodela faznog prstena."
        )

    # --------------------------------------------------------------
    # EXACT NEXT MAP
    # --------------------------------------------------------------

    (
        best_combination,
        best_probability,
        unrestricted,
        unrestricted_score,
        subproblems
    ) = exact_constrained_map(
        distribution
    )

    if not valid_next_numbers(
        best_combination
    ):

        raise RuntimeError(
            "Neispravna NEXT kombinacija."
        )

    next_numbers = tuple(
        int(number) + 1
        for number in best_combination
    )

    unrestricted_probability = math.exp(
        unrestricted_score
        - distribution.log_partition
    )

    if best_probability > (
        unrestricted_probability
        * (1.0 + 1.0e-10)
    ):

        raise RuntimeError(
            "Ograniceni maksimum je veci "
            "od globalnog maksimuma."
        )

    # --------------------------------------------------------------
    # KRATAK ISPIS
    # --------------------------------------------------------------

    print(path.name)

    print(
        f"VALIDACIJA | NLL {validation_loss:.8f}"
    )

    print(
        f"TEST       | NLL {test_loss:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(next_numbers)}"
    )

    # --------------------------------------------------------------
    # OPCIONA DIJAGNOSTIKA
    # --------------------------------------------------------------

    if DETAILS:

        print(
            f"KOLA       | {n}"
        )

        print(
            f"PRELAZI    | {n - 1}"
        )

        print(
            f"a          | {parameters.orbit.a:.6f}"
        )

        print(
            f"b          | {parameters.orbit.b:.6f}"
        )

        print(
            f"mu         | {parameters.orbit.mu:.6f}"
        )

        print(
            f"SCALE      | {parameters.scale:.6f}"
        )

        print(
            f"ORBIT LIMIT| {history.limited_steps}"
        )

        print(
            f"Q RANGE    | {factor_spread:.12e}"
        )

        print(
            f"LOG Z      | {distribution.log_partition:.12f}"
        )

        print(
            f"P(NEXT)    | {best_probability:.14e}"
        )

        print(
            f"MAP SOLVES | {subproblems}"
        )

        if unrestricted != best_combination:

            raw_numbers = tuple(
                int(number) + 1
                for number in unrestricted
            )

            print(
                f"RAW MAP    | {format_numbers(raw_numbers)}"
            )

            print(
                f"RAW P      | {unrestricted_probability:.14e}"
            )

    print()

    result = ModelResult(
        path=path,
        draws=draws,
        parameters=parameters,
        validation=validation_loss,
        test=test_loss,
        next_numbers=next_numbers,
        next_probability=best_probability,
        distribution=distribution,
        quantum_probabilities=probabilities.copy()
    )

    del history

    return result


# ======================================================================
# KANONSKA REPREZENTACIJA FAZNE RASPODELE
#
# Svaki binarni faktor L(a,b) moze se razviti kao:
#
# L(a,b) =
#
# C + U*a + V*b + J*a*b
#
# Tako dobijam:
#
# - individualne potencijale 39 brojeva
# - matricu interakcija stvarnih brojeva
#
# Ova reprezentacija koristi se samo za dijagnostiku
# jednakih NEXT rezultata.
# ======================================================================

def canonical_potentials(
    distribution
):

    n = len(
        distribution.order
    )

    nodes = np.zeros(
        n,
        dtype=np.float64
    )

    interactions = np.zeros(
        (n, n),
        dtype=np.float64
    )

    constant = (
        -distribution.log_partition
    )

    for position in range(n):

        first = int(
            distribution.order[position]
        )

        second = int(
            distribution.order[
                (position + 1) % n
            ]
        )

        factor = distribution.log_factors[
            position
        ]

        constant += factor[0, 0]

        nodes[first] += (
            factor[1, 0]
            - factor[0, 0]
        )

        nodes[second] += (
            factor[0, 1]
            - factor[0, 0]
        )

        interaction = (
            factor[1, 1]
            - factor[1, 0]
            - factor[0, 1]
            + factor[0, 0]
        )

        interactions[
            first,
            second
        ] += interaction

        interactions[
            second,
            first
        ] += interaction

    return (
        constant,
        nodes,
        interactions
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
#
# Proveravam:
#
# - ulazne istorije
# - kvantna merenja
# - raspored faznih orbita
# - naucene individualne potencijale
# - fazne interakcije izmedju stvarnih brojeva
#
# Ne menjam iste rezultate proizvoljno.
# ======================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.draws,
            second.draws
        )

        c1, u1, j1 = canonical_potentials(
            first.distribution
        )

        c2, u2, j2 = canonical_potentials(
            second.distribution
        )

        same_nodes = np.allclose(
            u1,
            u2,
            atol=1.0e-11,
            rtol=1.0e-10
        )

        same_interactions = np.allclose(
            j1,
            j2,
            atol=1.0e-11,
            rtol=1.0e-10
        )

        same_constant = np.isclose(
            c1,
            c2,
            atol=1.0e-11,
            rtol=1.0e-10
        )

        print(
            "PROVERA ISTOG NEXT REZULTATA"
        )

        print(first.path.name)
        print(second.path.name)

        if same_history:

            print(
                "Ulazne istorije su identicne."
            )

        elif (
            same_nodes
            and same_interactions
            and same_constant
        ):

            print(
                "UPOZORENJE | Razlicite istorije daju "
                "iste potencijale fazne raspodele."
            )

        else:

            print(
                "Razliciti fazni potencijali imaju "
                "isti dozvoljeni MAP maksimum."
            )

        if DETAILS:

            node_difference = float(
                np.linalg.norm(
                    u1 - u2
                )
            )

            interaction_difference = float(
                np.linalg.norm(
                    j1 - j2
                )
            )

            print(
                f"NODE DIFF  | {node_difference:.12e}"
            )

            print(
                f"EDGE DIFF  | {interaction_difference:.12e}"
            )

            print(
                f"P1         | {first.next_probability:.14e}"
            )

            print(
                f"P2         | {second.next_probability:.14e}"
            )

        print()


# ======================================================================
# MAIN
# ======================================================================

def main():

    # ==================================================================
    # CSV FAJLOVI
    # ==================================================================



    FILES = (
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
        Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
    )



    print("=" * 66)
    print("Quantum Gumowski Mira V1")
    print("Nonlinear Orbits | Phase Synchronization | Learned POVM")
    print("Qiskit 10 Qubits | Dynamic Phase Ring | Exact MAP")
    print("=" * 66)
    print()

    # --------------------------------------------------------------
    # PROVERA CSV FAJLOVA
    # --------------------------------------------------------------

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV fajl ne postoji: {path}"
            )

    # --------------------------------------------------------------
    # INTERNE DETERMINISTICKE MATEMATICKE PROVERE
    # --------------------------------------------------------------

    verify_gumowski_map()

    verify_zero_factors()

    verify_ring_model()

    verify_quantum_measurement()

    if DETAILS:

        print(
            f"QUBITS     | {TOTAL_QUBITS}"
        )

        print(
            f"AMPLITUDE  | {TOTAL_SPACE}"
        )

        print(
            f"ORBITE     | {N}"
        )

        print(
            f"WARMUP     | {WARMUP}"
        )

        print(
            f"KOMBINACIJE| {TOTAL_COMBINATIONS}"
        )

        print()

    # --------------------------------------------------------------
    # TRI NEZAVISNA MODELA
    # --------------------------------------------------------------

    results = []

    for path in FILES:

        result = run_model(
            path
        )

        results.append(result)

    check_duplicate_results(
        results
    )

    print("=" * 66)


# ======================================================================
# POKRETANJE
# ======================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Gumowski Mira V1
Nonlinear Orbits | Phase Synchronization | Learned POVM
Qiskit 10 Qubits | Dynamic Phase Ring | Exact MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.54663219
TEST       | NLL 16.54648056
NEXT       | 01 05 22 24 26 29 31

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.54826614
TEST       | NLL 16.54854688
NEXT       | 01 03 06 10 12 19 27

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.54547502
TEST       | NLL 16.54825802
NEXT       | 01 06 14 22 26 29 39

==================================================================
"""



"""
Originalna nelinearna funkcija:
f(x) = mu*x + 2*(1-mu)*x*x/(1+x*x)

Originalna rekurzija:
x_new = y + a*(1-b*y*y)*y + f(x)
y_new = -x + f(x_new)

Gumowski-Mira mapa koristi dve međusobno povezane nelinearne rekurentne jednačine:
- Svaki broj dobija sopstveno dvodimenzionalno dinamičko stanje.
- Istorijska kola usmeravaju evoluciju tih stanja.
- Učim parametre \(a,b,\mu\) hronološkom validacijom.
- Pratim povratke orbita, lokalnu stabilnost i međusobnu sinhronizaciju.
- Iz dinamike orbita formiram zajedničku prediktivnu raspodelu sedmorke.

Primena kao Chaotic Reservoir Computing — nelinearna memorija zasnovana na determinističkoj dinamici.


Gumowski-Mira mapu koristim za nelinearnu evoluciju istorijskih stanja, a Qiskit za faznu modulaciju, interferenciju i formiranje prediktivne raspodele direktno iz amplituda.

Qiskit amplitude direktno određuju verovatnoće sedmorki tokom validacije, testa i NEXT predikcije. 
Klasični deo računa orbite, parametre merenja, normalizaciju i maksimum raspodele.


- Originalne Gumowski-Mira jednačine sa istorijskim pobuđivanjem 39 orbita.
- Povratak orbite, lokalna stabilnost i fazna sinhronizacija.
- Qiskit 10 kubita sa kvantnim merenjem naučenim iz istorijskih prelaza.
- Zajednička raspodela sedmorke na dinamičkom faznom prstenu.
- Egzaktna normalizacija i MAP optimizacija.
- Hronološka validacija, nezavisni test i završno učenje na celoj istoriji.


Posebnost ovog modela je promenljiva geometrija svih 39 orbita. 
Dva broja mogu biti susedi u jednom kolu i veoma udaljeni u sledećem. 
Qiskit iz njihovih kompleksnih stanja i naučenog merenja neposredno formira faktore zajedničke prediktivne raspodele.

Istorijsko pobuđivanje i ograničenje ekstremnog ulaznog radijusa. 
Ugrađene su provere Jacobiana, Qiskit amplituda, normalizacije i globalnog maksimuma.
"""
