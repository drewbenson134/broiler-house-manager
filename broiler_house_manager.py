"""
Broiler House Manager v2 — Educational Simulation Game
=======================================================
Manage a commercial broiler flock from Day 1 to market weight (6 weeks).
Adjust environmental and nutritional inputs each week and learn how your
decisions interact across bird health, welfare, growth, and profitability.

New in v2:
  - Nutrition: Crude Protein % and Metabolizable Energy replace generic Feed Quality
  - Lighting: hours per day + light intensity (lux) replace single slider
  - Litter moisture is now CALCULATED from your inputs (not directly controlled)
  - Ammonia concentration (ppm) added as a calculated output
  - Delayed consequences: poor early management hurts later weeks
  - Student feedback: well done / tradeoffs / biological principle / reflection question

Run with:
    streamlit run broiler_house_manager.py
"""

# ============================================================
# SECTION 1: IMPORTS AND PAGE CONFIGURATION
# ============================================================

import streamlit as st
import pandas as pd
import altair as alt

st.set_page_config(
    page_title="Broiler House Manager",
    page_icon="🐔",
    layout="wide",
)

# ============================================================
# SECTION 2: CONSTANTS
# ============================================================

WEEKS = 6

# Age-specific optimal house temperature (°F).
# Chicks need ~90°F at placement; as feathering develops the target drops ~3°F/week.
# A temperature appropriate at Week 1 becomes a HEAT STRESS risk by Week 5–6.
OPTIMAL_TEMP = {1: 90, 2: 87, 3: 84, 4: 81, 5: 78, 6: 75}

# Phase-appropriate crude protein (%) targets.
# Starter: high CP for rapid skeletal/muscle development.
# Grower/Finisher: CP drops as maintenance needs dominate over lean accretion.
OPTIMAL_CP = {1: 22, 2: 22, 3: 20, 4: 20, 5: 18, 6: 18}

# Phase-appropriate metabolizable energy (kcal/kg) targets.
OPTIMAL_ME = {1: 2950, 2: 2950, 3: 3050, 4: 3050, 5: 3100, 6: 3100}

# Industry-reference weekly body weight GAIN (kg/bird) for well-managed flocks.
TARGET_GAIN = {1: 0.14, 2: 0.24, 3: 0.43, 4: 0.55, 5: 0.60, 6: 0.65}

# Cumulative target body weight (kg) at end of each week.
TARGET_BW = {1: 0.18, 2: 0.42, 3: 0.85, 4: 1.40, 5: 2.00, 6: 2.65}

# Humidity target band (%).
HUMIDITY_OPT = (50, 65)

# ============================================================
# SECTION 3: HELPER — CLAMP
# ============================================================

def clamp(value, lo, hi):
    """Restrict a number to [lo, hi]."""
    return max(lo, min(hi, value))


# ============================================================
# SECTION 4: CORE SIMULATION — CALCULATED ENVIRONMENT
# ============================================================

def calculate_litter_moisture(week, temp, humidity, ventilation,
                               stocking_density, crude_protein):
    """
    Estimate litter moisture content (%).

    Litter moisture is NOT directly controlled — it emerges from the
    interaction of bird age, nutrition, stocking density, humidity,
    ventilation, and temperature.

    Target: < 25 %  |  Problematic: > 35 %  |  Critical: > 45 %

    Biological drivers:
      - Birds excrete ~2× their body weight in water per day (mainly urine).
      - Uric acid in manure is hydrolysed to ammonia + CO2 + water by urease bacteria.
      - Higher dietary CP → more uric acid → more urease substrate → wetter litter.
      - Ventilation is the primary tool to evaporate that moisture.
      - Humidity limits evaporation capacity.
      - Warmer air holds more moisture and promotes faster evaporation.
    """
    # Base moisture rises as birds age and excrete more per m²
    base = 18 + (week - 1) * 3.0            # 18 % week 1 → 33 % week 6

    # High ambient humidity limits evaporation from litter surface
    humidity_effect = (humidity - 55) * 0.25  # neutral at 55 %

    # Ventilation is the lever students have to dry litter
    vent_effect = -(ventilation - 5) * 1.8    # each step above 5 removes ~1.8 % moisture

    # Crowding increases excretion per unit floor area
    density_effect = (stocking_density - 25) * 0.5

    # Excess CP → excess uric acid excretion → urease reaction releases water
    cp_effect = max(0, crude_protein - 20) * 0.6

    # Warmer-than-optimal air accelerates surface evaporation
    opt = OPTIMAL_TEMP[week]
    temp_effect = -(temp - opt) * 0.15        # above optimal dries litter slightly

    moisture = base + humidity_effect + vent_effect + density_effect + cp_effect + temp_effect
    return round(clamp(moisture, 10, 60), 1)


def calculate_ammonia(litter_moisture, temp, stocking_density,
                      crude_protein, ventilation, ammonia_carryover=0.0):
    """
    Estimate ammonia concentration (ppm) in house air.

    Ranges:  0–10 ppm = excellent  |  10–20 = acceptable  |
             20–30 = concerning     |  30–50 = poor        |  > 50 = severe

    Design principles (emergent, not additive):
      1. Litter moisture is the PRIMARY driver with a non-linear threshold:
         dry litter produces very little NH3; above ~30 % it accelerates sharply.
      2. Temperature amplifies urease reaction rate (Arrhenius effect) AND
         interacts with moisture — warm + wet is multiplicatively worse.
      3. Ventilation is a REMOVAL fraction, not a simple subtraction.
         High ventilation clears NH3 strongly even with moderately wet litter;
         low ventilation traps production inside the house.
      4. Stocking density and crude protein raise the substrate pool
         (more uric acid per m²) via a combined substrate multiplier.
      5. Carryover: NH3 already absorbed into litter contributes a persistent
         baseline so problems worsen progressively across weeks.
    """
    # ── Step 1: Moisture-driven production (non-linear threshold) ──────────
    # Below 20 %: urease bacteria are moisture-limited — very little activity.
    # 20–30 %: rising; each percent matters more.
    # 30–40 %: steep acceleration as free water enables rapid urease activity.
    # Above 40 %: near-saturated litter; production plateaus at high level.
    if litter_moisture < 20:
        moisture_production = max(0, litter_moisture - 10) * 0.2     # 0 → 2
    elif litter_moisture < 30:
        moisture_production = 2.0 + (litter_moisture - 20) * 1.2     # 2 → 14
    elif litter_moisture < 40:
        moisture_production = 14.0 + (litter_moisture - 30) * 2.5    # 14 → 39
    else:
        moisture_production = 39.0 + (litter_moisture - 40) * 4.0    # 39 → 79+

    # ── Step 2: Temperature amplification ──────────────────────────────────
    # Each 10 °F above 70 °F accelerates urease ~25 % (simplified Arrhenius).
    temp_multiplier = 1.0 + max(0, temp - 70) * 0.025   # 1.0 at 70 °F → 1.5 at 90 °F

    # ── Step 3: Temperature × moisture interaction ──────────────────────────
    # The combination of warm AND wet litter creates disproportionately high NH3.
    # This only becomes significant when BOTH are elevated simultaneously.
    if temp > 80 and litter_moisture > 30:
        interaction_bonus = (temp - 80) * (litter_moisture - 30) * 0.04
    else:
        interaction_bonus = 0.0

    # ── Step 4: Substrate multiplier (density + CP) ────────────────────────
    # These scale the amount of uric acid available for conversion.
    # Made additive (not multiplicative) to avoid runaway amplification.
    density_bonus = clamp((stocking_density - 20) / 20, 0, 1.0) * 0.25
    cp_bonus      = clamp((crude_protein - 18) / 8,     0, 1.0) * 0.20
    substrate_multiplier = 1.0 + density_bonus + cp_bonus   # 1.0 → 1.45

    # ── Step 5: Raw production before ventilation ──────────────────────────
    raw = (moisture_production * temp_multiplier + interaction_bonus) * substrate_multiplier

    # ── Step 6: Ventilation as a REMOVAL FRACTION ──────────────────────────
    # Ventilation physically exhausts air from the house; it removes a
    # proportion of ammonia rather than subtracting a fixed amount.
    # At vent = 1 (nearly closed): only ~8 % removed — NH3 accumulates.
    # At vent = 5 (moderate):       ~50 % removed.
    # At vent = 10 (maximum):        ~85 % removed.
    vent_removal_fraction = 0.08 + (ventilation - 1) / 9 * 0.77
    after_ventilation = raw * (1.0 - vent_removal_fraction)

    # ── Step 7: Carryover from previous weeks ──────────────────────────────
    # NH3 absorbed into litter pores and deep layers re-volatilises next week.
    # 25 % of last week's house concentration persists as a baseline.
    carryover_contribution = ammonia_carryover * 0.25

    ppm = after_ventilation + carryover_contribution
    return round(clamp(ppm, 0, 80), 1)


def calculate_heat_stress(week, temp, humidity):
    """
    Return (risk_label, stress_score 0–100).

    Older birds are LESS tolerant of heat because:
      - Increased metabolic heat production (faster growth rate)
      - Decreased surface-area-to-body-mass ratio
    High humidity compounds heat stress by limiting evaporative cooling.
    """
    opt = OPTIMAL_TEMP[week]
    # Tolerance window narrows as birds grow and metabolic rate increases
    tolerance = max(3, 6 - (week - 1) * 0.5)   # 6 °F in week 1, ~3.5 °F in week 6

    excess = temp - (opt + tolerance)
    if excess <= 0:
        return "None", 0.0

    # Humidity multiplier: each % above 65 reduces evaporative cooling efficiency
    humidity_factor = 1.0 + max(0, humidity - 65) * 0.02
    score = excess * 10 * humidity_factor
    score = min(score, 100.0)

    if score < 20:
        label = "Mild"
    elif score < 50:
        label = "Moderate"
    else:
        label = "Severe"

    return label, round(score, 1)


# ============================================================
# SECTION 5: CORE SIMULATION — BIRD PERFORMANCE
# ============================================================

def calculate_growth(week, temp, stocking_density, crude_protein, me_kcal,
                     light_hours, ammonia_ppm, heat_stress_score, stress_index):
    """
    Return (actual_gain_kg, pct_of_target).

    Growth is limited by the weakest link — nutrition, environment,
    health, or cumulative stress from earlier weeks.
    """
    target = TARGET_GAIN[week]
    opt = OPTIMAL_TEMP[week]
    temp_dev = abs(temp - opt)

    # Cold stress in brooding phase has a steeper growth penalty
    if week <= 2 and temp < opt:
        temp_factor = max(0.5, 1.0 - temp_dev * 0.04)
    else:
        temp_factor = max(0.5, 1.0 - temp_dev * 0.025)

    # Protein-energy balance: both under- and over-supply limit lean growth
    opt_cp = OPTIMAL_CP[week]
    opt_me = OPTIMAL_ME[week]
    cp_factor = max(0.7, 1.0 - abs(crude_protein - opt_cp) * 0.025)
    me_factor = max(0.75, min(1.05, me_kcal / opt_me))

    # Adequate light is needed for feeding time; too much causes sleep deprivation
    if light_hours < 16:
        light_factor = 0.92
    elif light_hours > 20:
        light_factor = 0.97
    else:
        light_factor = 1.0

    # Ammonia reduces feed intake, damages gut mucosa, and forces energy toward
    # immune activation — all three cut directly into body weight gain.
    # Threshold effect: below 10 ppm negligible; above 25 ppm steep decline.
    if ammonia_ppm < 10:
        ammonia_factor = 1.0
    elif ammonia_ppm < 25:
        ammonia_factor = 1.0 - (ammonia_ppm - 10) / 15 * 0.15   # 1.0 → 0.85
    elif ammonia_ppm < 50:
        ammonia_factor = 0.85 - (ammonia_ppm - 25) / 25 * 0.25  # 0.85 → 0.60
    else:
        ammonia_factor = max(0.45, 0.60 - (ammonia_ppm - 50) / 30 * 0.15)  # 0.60 → 0.45

    # Crowding limits access to feeders and drinkers
    density_factor = max(0.75, 1.0 - max(0, stocking_density - 25) * 0.012)

    # Heat stress redirects blood flow away from the GI tract, reducing absorption
    heat_factor = max(0.65, 1.0 - heat_stress_score * 0.005)

    # Cumulative stress from previous weeks causes lasting growth retardation
    stress_factor = max(0.75, 1.0 - stress_index * 0.15)

    actual = (target * temp_factor * cp_factor * me_factor *
              light_factor * ammonia_factor * density_factor *
              heat_factor * stress_factor)

    return round(actual, 3), round((actual / target) * 100, 1)


def calculate_fcr(week, gain_pct, ammonia_ppm, crude_protein,
                  me_kcal, heat_stress_score, stocking_density):
    """
    Feed Conversion Ratio (kg feed / kg gain). Lower = better.

    Stressed birds use feed energy for thermoregulation, immune function,
    and tissue repair instead of muscle deposition.
    """
    # Industry base FCR rises slightly each week as maintenance needs grow
    base = {1: 1.40, 2: 1.50, 3: 1.60, 4: 1.65, 5: 1.70, 6: 1.75}[week]

    # Growth inefficiency directly worsens FCR
    growth_pen = max(0, (100 - gain_pct) / 100 * 0.35)

    # Chronic ammonia exposure forces birds to direct nutrients toward immune
    # repair and mucus replacement rather than muscle deposition, raising FCR.
    if ammonia_ppm < 10:
        ammonia_pen = 0.0
    elif ammonia_ppm < 25:
        ammonia_pen = (ammonia_ppm - 10) / 15 * 0.10   # 0 → 0.10
    elif ammonia_ppm < 50:
        ammonia_pen = 0.10 + (ammonia_ppm - 25) / 25 * 0.20  # 0.10 → 0.30
    else:
        ammonia_pen = min(0.50, 0.30 + (ammonia_ppm - 50) / 30 * 0.20)  # 0.30 → 0.50

    # Heat stress: panting and thermoregulation burn calories
    heat_pen = heat_stress_score * 0.003

    # Protein–energy imbalance reduces conversion efficiency
    opt_cp = OPTIMAL_CP[week]
    opt_me = OPTIMAL_ME[week]
    pe_pen = (abs(crude_protein - opt_cp) * 0.015
              + max(0, (opt_me - me_kcal) / 100) * 0.02)

    # Overcrowding lowers average feed access and increases competition
    density_pen = max(0, (stocking_density - 30) * 0.008)

    fcr = base + growth_pen + ammonia_pen + heat_pen + pe_pen + density_pen
    return clamp(round(fcr, 2), 1.3, 3.0)


def calculate_footpad_risk(litter_moisture, ammonia_ppm, wet_litter_weeks):
    """
    Return (risk_label, score) for Footpad Dermatitis (FPD).

    FPD is caused by prolonged contact with wet, ammonia-rich litter.
    It develops progressively — early wet litter sensitizes tissue and
    amplifies risk in later weeks (a key 'delayed consequence').

    Low: < 10  |  Moderate: 10–25  |  High: > 25
    """
    # Current-week conditions
    current = (max(0, litter_moisture - 22) * 1.2
               + max(0, ammonia_ppm - 15) * 0.4)

    # History multiplier: already-damaged tissue is far more susceptible
    history_penalty = wet_litter_weeks * 4.0

    score = current + history_penalty

    if score < 10:
        label = "Low"
    elif score < 25:
        label = "Moderate"
    else:
        label = "High"

    return label, round(score, 1)


def calculate_mortality(week, temp, stocking_density, ammonia_ppm,
                         litter_moisture, heat_stress_score,
                         stress_index, high_ammonia_weeks):
    """
    Weekly mortality risk (%). Baseline in good conditions: ~0.4 %/week.

    Delayed consequence: prior weeks of high ammonia impair respiratory
    immunity, making birds more vulnerable to secondary infections.
    """
    opt = OPTIMAL_TEMP[week]
    temp_dev = abs(temp - opt)

    # Young chicks have higher cold-mortality sensitivity
    if week <= 2 and temp < opt:
        temp_mort = (temp_dev / 8) ** 2 * 2.5
    else:
        temp_mort = (temp_dev / 10) ** 2 * 2.0

    density_mort = max(0, ((stocking_density - 25) / 15) ** 2 * 1.5)
    # Ammonia mortality is threshold-driven: respiratory cilia fail above ~25 ppm,
    # allowing secondary bacterial/viral infections to take hold.
    if ammonia_ppm < 10:
        ammonia_mort = 0.0
    elif ammonia_ppm < 25:
        ammonia_mort = (ammonia_ppm - 10) / 15 * 0.30   # 0 → 0.30 %
    elif ammonia_ppm < 50:
        ammonia_mort = 0.30 + (ammonia_ppm - 25) / 25 * 1.20  # 0.30 → 1.50 %
    else:
        ammonia_mort = min(4.0, 1.50 + (ammonia_ppm - 50) / 30 * 2.50)  # 1.50 → 4.0 %
    litter_mort  = max(0, (litter_moisture - 30) * 0.06)
    heat_mort      = heat_stress_score * 0.012

    # Delayed: each prior high-ammonia week compromises respiratory cilia
    respiratory_pen = high_ammonia_weeks * 0.08

    stress_mort     = stress_index * 0.15

    total = (0.4 + temp_mort + density_mort + ammonia_mort
             + litter_mort + heat_mort + respiratory_pen + stress_mort)
    return clamp(round(total, 2), 0.1, 15.0)


def calculate_welfare_score(week, temp, stocking_density, ammonia_ppm,
                              litter_moisture, heat_stress_score, fpd_score,
                              light_hours, light_lux):
    """
    Welfare Score (0–100). Integrates the five freedoms:
      freedom from discomfort (temp, litter), freedom from pain (FPD),
      freedom from disease (ammonia, immunity), freedom to express behaviour
      (density, light), freedom from fear/distress (light intensity).
    """
    score = 100.0

    # Thermal comfort
    temp_dev = abs(temp - OPTIMAL_TEMP[week])
    score -= clamp(temp_dev * 2.5, 0, 25)

    # Space allowance is the dominant welfare determinant in broiler systems
    score -= clamp(((stocking_density - 20) / 20) * 45, 0, 45)

    # Ammonia causes corneal damage (pain), nasal irritation, and chronic
    # respiratory inflammation — all directly measurable welfare impairments.
    if ammonia_ppm < 5:
        ammonia_welfare_pen = 0.0
    elif ammonia_ppm < 20:
        ammonia_welfare_pen = (ammonia_ppm - 5) / 15 * 15    # 0 → 15
    elif ammonia_ppm < 50:
        ammonia_welfare_pen = 15 + (ammonia_ppm - 20) / 30 * 25  # 15 → 40
    else:
        ammonia_welfare_pen = min(50, 40 + (ammonia_ppm - 50) / 30 * 10)  # 40 → 50
    score -= ammonia_welfare_pen

    # Footpad lesions are a direct welfare indicator used in certification schemes
    score -= clamp(fpd_score * 0.5, 0, 20)

    # Heat stress triggers panting, ataxia, and death at extremes
    score -= clamp(heat_stress_score * 0.25, 0, 15)

    # Light: too dim = can't express behaviour; too bright = aggression + stress
    if light_lux < 10:
        score -= (10 - light_lux) * 0.5
    elif light_lux > 30:
        score -= (light_lux - 30) * 0.3

    # Extended photoperiod denies rest; linked to leg disorders
    if light_hours > 20:
        score -= (light_hours - 20) * 1.0

    return clamp(round(score, 1), 0, 100)


def calculate_economics(week, gain_kg, fcr, mortality_pct, stocking_density,
                          temp, ventilation, me_kcal, cumulative_birds_lost):
    """
    Return (weekly_profit, revenue, feed_cost, energy_cost) per 1,000 initial birds.

    Economics forces students to confront the density/welfare tradeoff:
    high density boosts flock output but drives up FCR, mortality, and
    treatment costs that erode the profit advantage.
    """
    # Surviving birds this week
    surviving_frac = max(0, 1.0 - cumulative_birds_lost / 100)
    n_birds = 1000 * surviving_frac

    total_gain_kg = gain_kg * n_birds

    # Live-weight market price (simplified, $/kg)
    market_price = 1.20
    revenue = total_gain_kg * market_price

    # Feed cost: higher-energy diets cost more per kg
    feed_price = 0.30 + (me_kcal - 2900) / 200 * 0.04   # $0.30–$0.42/kg
    feed_cost = fcr * total_gain_kg * feed_price

    # Energy (heating/cooling): deviating from optimal temp costs money
    opt = OPTIMAL_TEMP[week]
    temp_dev = abs(temp - opt)
    energy_cost = temp_dev * 0.8 + ventilation * 0.5

    profit = revenue - feed_cost - energy_cost
    return (round(profit, 2), round(revenue, 2),
            round(feed_cost, 2), round(energy_cost, 2))


# ============================================================
# SECTION 6: MASTER CALCULATION — RUNS ALL FUNCTIONS IN ORDER
# ============================================================

def calculate_all_outputs(week, temp, humidity, ventilation, stocking_density,
                           crude_protein, me_kcal, light_hours, light_lux,
                           stress_index, wet_litter_weeks, high_ammonia_weeks,
                           cumulative_birds_lost, ammonia_carryover=0.0):
    """
    Call every calculation function in the correct dependency order and
    return a single dict of all outputs for this week.

    Dependency chain:
      litter_moisture → ammonia → heat_stress → growth → fcr
                    → footpad_risk → mortality → welfare → economics
    """
    litter_moisture = calculate_litter_moisture(
        week, temp, humidity, ventilation, stocking_density, crude_protein)

    ammonia_ppm = calculate_ammonia(
        litter_moisture, temp, stocking_density, crude_protein, ventilation,
        ammonia_carryover)

    heat_label, heat_score = calculate_heat_stress(week, temp, humidity)

    gain_kg, gain_pct = calculate_growth(
        week, temp, stocking_density, crude_protein, me_kcal,
        light_hours, ammonia_ppm, heat_score, stress_index)

    fcr = calculate_fcr(
        week, gain_pct, ammonia_ppm, crude_protein, me_kcal,
        heat_score, stocking_density)

    fpd_label, fpd_score = calculate_footpad_risk(
        litter_moisture, ammonia_ppm, wet_litter_weeks)

    mortality = calculate_mortality(
        week, temp, stocking_density, ammonia_ppm, litter_moisture,
        heat_score, stress_index, high_ammonia_weeks)

    welfare = calculate_welfare_score(
        week, temp, stocking_density, ammonia_ppm, litter_moisture,
        heat_score, fpd_score, light_hours, light_lux)

    profit, revenue, feed_cost, energy_cost = calculate_economics(
        week, gain_kg, fcr, mortality, stocking_density,
        temp, ventilation, me_kcal, cumulative_birds_lost)

    # Protein-to-energy balance score (0–100; 100 = perfectly matched)
    cp_ratio = crude_protein / OPTIMAL_CP[week]
    me_ratio  = me_kcal / OPTIMAL_ME[week]
    pe_balance = round(clamp(100 - abs(cp_ratio - me_ratio) * 200, 0, 100), 1)

    return {
        "litter_moisture": litter_moisture,
        "ammonia_ppm":     ammonia_ppm,
        "heat_stress":     heat_label,
        "heat_score":      heat_score,
        "gain_kg":         gain_kg,
        "gain_pct":        gain_pct,
        "fcr":             fcr,
        "fpd_risk":        fpd_label,
        "fpd_score":       fpd_score,
        "mortality":       mortality,
        "welfare":         welfare,
        "pe_balance":      pe_balance,
        "profit":          profit,
        "revenue":         revenue,
        "feed_cost":       feed_cost,
        "energy_cost":     energy_cost,
    }


# ============================================================
# SECTION 7: CUMULATIVE STATE UPDATE
# ============================================================

def update_cumulative_state(week, outputs, inputs):
    """
    After each week, update the persistent stress trackers in session state.
    These create the 'delayed consequences' mechanic.
    """
    lm  = outputs["litter_moisture"]
    nh3 = outputs["ammonia_ppm"]
    hs  = outputs["heat_score"]

    # Build up the stress index — affects growth potential in future weeks
    delta = 0.0
    if nh3 > 25:    delta += 0.06
    elif nh3 > 15:  delta += 0.03
    if lm > 35:     delta += 0.04
    elif lm > 28:   delta += 0.02
    if hs > 30:     delta += 0.05
    elif hs > 15:   delta += 0.02

    opt = OPTIMAL_TEMP[week]
    if abs(inputs["temp"] - opt) > 10:
        delta += 0.04

    st.session_state.stress_index = clamp(
        st.session_state.stress_index + delta, 0, 0.5)

    if lm > 30:
        st.session_state.wet_litter_weeks += 1

    if nh3 > 25:
        st.session_state.high_ammonia_weeks += 1

    # Store this week's NH3 as carryover — 25 % will persist into next week's baseline
    st.session_state.ammonia_carryover = nh3

    st.session_state.cumulative_birds_lost = clamp(
        st.session_state.cumulative_birds_lost + outputs["mortality"], 0, 60)


# ============================================================
# SECTION 8: STUDENT FEEDBACK GENERATOR
# ============================================================

def generate_weekly_feedback(week, inputs, outputs,
                               stress_index, wet_litter_weeks, high_ammonia_weeks):
    """
    Return a dict with four student-facing feedback categories:
      well_done   — list of strings: things managed well this week
      tradeoffs   — list of strings: decisions that helped one metric but hurt another
      warnings    — list of (severity, message) tuples for inline alerts
      principle   — (title, text): one core biological principle illustrated this week
      reflection  — string: one reflective question for the student
    """
    temp     = inputs["temp"]
    humidity = inputs["humidity"]
    vent     = inputs["ventilation"]
    density  = inputs["stocking_density"]
    cp       = inputs["crude_protein"]
    me       = inputs["me_kcal"]
    lh       = inputs["light_hours"]
    lux      = inputs["light_lux"]

    lm       = outputs["litter_moisture"]
    nh3      = outputs["ammonia_ppm"]
    hs       = outputs["heat_stress"]
    gain_pct = outputs["gain_pct"]
    fpd      = outputs["fpd_risk"]
    welfare  = outputs["welfare"]

    opt_temp = OPTIMAL_TEMP[week]
    opt_cp   = OPTIMAL_CP[week]
    opt_me   = OPTIMAL_ME[week]

    well_done = []
    tradeoffs = []
    warnings  = []

    # ── Temperature ──────────────────────────────────────────
    temp_dev = abs(temp - opt_temp)
    if temp_dev <= 2:
        well_done.append(
            f"Temperature perfectly managed ({temp}°F, target {opt_temp}°F). "
            "Birds are in their thermoneutral zone — energy goes to growth, not regulation.")
    elif week <= 2 and temp < 88:
        warnings.append(("error",
            f"🚨 Cold stress: {temp}°F in Week {week}. "
            "Chicks under 14 days cannot thermoregulate. Huddling and piling increase "
            "smothering mortality; cold-stunted birds show lasting growth retardation."))
    elif week >= 4 and temp > opt_temp + 5:
        warnings.append(("error",
            f"🚨 Heat stress ({hs}): {temp}°F in Week {week}. "
            "Older birds produce more metabolic heat and have less surface area relative to mass — "
            "heat tolerance decreases as birds grow. Panting birds reduce feed intake and divert "
            "energy from growth to thermoregulation."))
    elif temp_dev > 5:
        warnings.append(("warning",
            f"⚠️ Temperature ({temp}°F) deviates {temp_dev}°F from the Week {week} "
            f"target ({opt_temp}°F). Even moderate deviations reduce growth efficiency."))

    # ── Ventilation–Temperature tradeoff ─────────────────────
    if vent >= 7 and week <= 2 and temp < opt_temp - 2:
        tradeoffs.append(
            f"High ventilation ({vent}/10) improved air quality and litter dryness "
            f"but is competing with heat in the brooding phase — house temperature "
            f"is {opt_temp - temp}°F below target. "
            "The ventilation–heat balance is the central management challenge of brooding.")

    if vent <= 3 and week >= 4:
        tradeoffs.append(
            f"Low ventilation ({vent}/10) is preserving house heat, but by Week {week} "
            "birds are producing significant metabolic heat and CO₂. "
            "Underventilation causes ammonia and humidity to accumulate faster than in early weeks.")

    # ── Ammonia — level + root cause ─────────────────────────
    if nh3 >= 50:
        warnings.append(("error",
            f"🚨 Severe ammonia: {nh3:.0f} ppm. At this concentration birds experience "
            "corneal burns, chronic respiratory inflammation, and sharply elevated mortality. "
            "Immediate action is required — increase ventilation and address litter quality now."))
    elif nh3 >= 30:
        warnings.append(("error",
            f"🚨 Poor air quality: {nh3:.0f} ppm. Above 25 ppm, NH₃ destroys respiratory cilia, "
            "opening the door to Newcastle disease, Infectious Bronchitis, and Mycoplasma. "
            "Growth rate and FCR are being significantly impaired this week."))
    elif nh3 >= 20:
        warnings.append(("warning",
            f"⚠️ Concerning ammonia: {nh3:.0f} ppm. Cilia function is impaired at this level. "
            "Birds are experiencing sub-clinical respiratory stress that will reduce feed intake "
            "and growth efficiency. Adjust ventilation and/or dietary CP."))
    elif nh3 >= 10:
        warnings.append(("warning",
            f"⚠️ Acceptable but elevated ammonia: {nh3:.0f} ppm. "
            "This is not yet damaging, but the trend matters — "
            "if litter continues to accumulate moisture, levels will climb rapidly next week."))
    else:
        well_done.append(
            f"Excellent air quality: {nh3:.0f} ppm ammonia (target: < 10 ppm). "
            "Clean air protects ciliary clearance, supports feed intake, and reduces disease risk.")

    # Root-cause diagnosis — tell students WHY ammonia is at this level
    if nh3 >= 20:
        causes = []
        if lm > 35:
            causes.append(f"wet litter ({lm:.0f}%) is providing abundant substrate for urease bacteria")
        if vent <= 3:
            causes.append(f"low ventilation ({vent}/10) is trapping NH₃ inside the house instead of exhausting it")
        if temp > 82 and lm > 28:
            causes.append(f"warm temperature ({temp}°F) is accelerating ammonia volatilization from the moist litter surface")
        if cp > OPTIMAL_CP[week] + 2:
            causes.append(f"excess crude protein ({cp}% vs. {OPTIMAL_CP[week]}% target) is increasing uric acid excretion into the litter")
        if st.session_state.get("ammonia_carryover", 0) > 20:
            causes.append("residual NH₃ from last week is still re-volatilising from deep litter layers")
        if causes:
            cause_str = "; ".join(causes)
            tradeoffs.append(f"Ammonia is elevated because: {cause_str}. "
                             "Addressing the highest-impact factor first (usually ventilation or litter moisture) "
                             "will produce the fastest improvement.")

    # Positive reinforcement when ventilation is actively controlling NH3
    if nh3 < 15 and vent >= 7 and lm > 28:
        well_done.append(
            f"Good use of ventilation ({vent}/10): even with moderately wet litter ({lm:.0f}%), "
            "high air exchange kept ammonia at {nh3:.0f} ppm. "
            "This illustrates why ventilation is the fastest lever for air quality management.")

    # ── Litter moisture ───────────────────────────────────────
    if lm > 40:
        warnings.append(("error",
            f"🚨 Critically wet litter ({lm:.0f}%). Birds are standing in saturated substrate. "
            "Footpad dermatitis (painful ulcers), hock burn, and systemic infections "
            "will be widespread. This also maximises ammonia production."))
    elif lm > 30:
        warnings.append(("warning",
            f"⚠️ Wet litter ({lm:.0f}%). Check ventilation, drinker lines, and "
            "stocking density. Wet spots accelerate Clostridium growth and coccidial oocyst "
            "sporulation. Consider adjusting dietary CP to reduce uric acid excretion."))
    elif lm < 25:
        well_done.append(
            f"Litter moisture well-controlled ({lm:.0f}%, target < 25%). "
            "Dry litter limits urease activity, reduces NH₃ production, and protects footpads.")

    # ── Nutrition — crude protein ─────────────────────────────
    cp_dev = cp - opt_cp
    if abs(cp_dev) <= 1:
        well_done.append(
            f"Crude protein on target ({cp}% vs. {opt_cp}% for Week {week}). "
            "Efficient N utilisation reduces uric acid excretion, keeping litter drier.")
    elif cp_dev > 2:
        tradeoffs.append(
            f"Excess crude protein ({cp}% vs. {opt_cp}% recommended) increases uric acid "
            "excretion. This wetted litter and raised ammonia — a classic protein–litter quality "
            "tradeoff. Feeding more CP than birds can use for muscle synthesis "
            "wastes money and degrades air quality.")
        warnings.append(("warning",
            f"⚠️ Crude protein too high ({cp}% vs. {opt_cp}% target). "
            "Excess dietary N is deaminated and excreted as uric acid, wetting litter."))
    elif cp_dev < -2:
        warnings.append(("warning",
            f"⚠️ Crude protein too low ({cp}% vs. {opt_cp}% target). "
            "Limiting amino acids (especially methionine and lysine) constrain muscle protein "
            "synthesis and suppress immune function."))

    # ── Nutrition — metabolizable energy ─────────────────────
    if me < opt_me - 100:
        warnings.append(("warning",
            f"⚠️ Metabolizable energy low ({me} vs. {opt_me} kcal/kg target). "
            "Energy is the primary driver of growth rate. "
            "Below-target ME slows weight gain even when protein is adequate, "
            "because amino acids are catabolized for fuel instead of incorporated into muscle."))
    elif me >= opt_me - 50:
        well_done.append(
            f"Metabolizable energy on target ({me} kcal/kg). "
            "Energy supply matches the birds' growth-phase requirements.")

    # ── Stocking density ──────────────────────────────────────
    if density > 33:
        warnings.append(("error",
            f"🚨 Stocking density ({density} birds/m²) exceeds most welfare certification limits. "
            "Dense flocks amplify every environmental problem: more manure per m², worse litter "
            "quality, higher ammonia, limited feeder/drinker access, and higher disease transmission rate."))
        tradeoffs.append(
            f"High stocking density ({density} birds/m²) maximises potential house output "
            "per cycle but creates compounding welfare, health, and litter quality costs — "
            "the central economic–welfare tradeoff in commercial broiler production.")
    elif density <= 22:
        well_done.append(
            f"Conservative stocking density ({density} birds/m²) supports good welfare, "
            "litter quality, and individual bird access to resources.")

    # ── Lighting ──────────────────────────────────────────────
    if 16 <= lh <= 18:
        well_done.append(
            f"Optimal photoperiod ({lh} h/day, {lux} lux). "
            "Birds have adequate feeding time and a rest period that supports leg health.")
    elif lh > 20:
        tradeoffs.append(
            f"Extended photoperiod ({lh} h/day) increased feeding opportunity "
            "but chronic light exposure elevates corticosterone (a stress hormone) "
            "and is associated with tibial dyschondroplasia and Sudden Death Syndrome.")

    if lux > 30:
        warnings.append(("warning",
            f"⚠️ Light intensity ({lux} lux) above recommended range (15–25 lux). "
            "High-intensity light increases activity, aggression, and fearfulness in broilers."))
    elif lux < 10:
        warnings.append(("warning",
            f"⚠️ Light intensity very low ({lux} lux). "
            "Birds may struggle to locate feed and water, reducing daily intake."))

    # ── Delayed consequences ──────────────────────────────────
    if high_ammonia_weeks >= 2:
        warnings.append(("warning",
            f"⚠️ Cumulative respiratory risk: {high_ammonia_weeks} weeks of elevated ammonia "
            "have compromised ciliary defence. Birds are now more susceptible to secondary "
            "bacterial and viral infections — effects that persist even if air quality improves."))
    if wet_litter_weeks >= 2:
        warnings.append(("warning",
            f"⚠️ Cumulative footpad risk: {wet_litter_weeks} weeks of wet litter "
            "have sensitised footpad tissue. FPD risk remains elevated even after litter dries "
            "because early epidermal damage lowered the threshold for new lesions."))

    # ── Biological principle for this week ────────────────────
    principles = {
        1: ("Brooding: The Critical Window",
            "The first 7 days are the highest-risk period of broiler production. "
            "Day-old chicks lack mature thermoregulation capacity and have a naive immune system. "
            "Getting temperature, ventilation, and nutrition right in Week 1 sets the growth "
            "trajectory for the entire 42-day grow-out. Failures here cannot be fully recovered."),
        2: ("Thermoregulation Development",
            "Between days 7–14, chicks progressively develop the ability to self-regulate body "
            "temperature. As feathering advances, metabolic heat production rises and the optimal "
            "house temperature drops. This transition period determines when ventilation can be "
            "safely increased — the ventilation–heat balance shifts every few days."),
        3: ("Protein–Energy Interactions in Feed",
            "Dietary crude protein and metabolizable energy must be matched to phase requirements. "
            "Amino acids (from CP) are the building blocks of muscle; ME provides the energy to "
            "assemble them. If ME is too low, amino acids are catabolised for fuel (wasting protein). "
            "If CP exceeds what birds can use, excess nitrogen is excreted as uric acid — "
            "directly wetting litter and fuelling ammonia production."),
        4: ("Litter Ecology and Ammonia Chemistry",
            "Broiler litter is a living microbial ecosystem. Urease-producing bacteria decompose "
            "uric acid to ammonia, CO₂, and water. Litter moisture is the master regulator: "
            "above 30%, urease activity increases non-linearly. Ventilation is the primary "
            "management lever — it simultaneously dries litter AND dilutes ammonia from house air. "
            "Stocking density and dietary CP both feed into the urease substrate pool."),
        5: ("Heat Stress Physiology in Finishing Birds",
            "As birds approach market weight, their surface-area-to-body-mass ratio decreases, "
            "reducing their ability to dissipate metabolic heat. Heat stress activates the "
            "hypothalamic–pituitary–adrenal (HPA) axis, suppressing IGF-1 (the primary growth "
            "hormone) and redistributing blood flow away from the gastrointestinal tract. "
            "This impairs nutrient absorption and raises FCR — meaning the same amount of feed "
            "produces less body weight gain."),
        6: ("Economics of the Finishing Phase",
            "The final week involves the highest absolute feed consumption and weight gain. "
            "FCR sensitivity to health and welfare challenges peaks here — even mild ammonia "
            "or heat stress translates directly into measurable profit losses. "
            "Every 0.1 point of FCR improvement across a 1,000-bird flock reduces feed cost "
            "by $20–$30 in this week alone. This is why consistent management across all "
            "6 weeks matters: the finish line rewards accumulated good decisions."),
    }
    principle_title, principle_text = principles[week]

    # ── Reflection question ───────────────────────────────────
    reflections = {
        1: ("Why is the brooding phase (Weeks 1–2) considered the most critical period "
            "in broiler production, even though birds are smallest then?"),
        2: ("If you increased ventilation to reduce ammonia, what new risk did you introduce, "
            "and what management action could mitigate it?"),
        3: ("How does feeding excess dietary protein affect litter quality and air composition "
            "in the house? What does this tell you about the CP–litter tradeoff?"),
        4: ("What is the relationship between stocking density, litter moisture, and footpad "
            "health? Why does footpad dermatitis risk persist even after litter improves?"),
        5: ("Heat stress in Week 5 raises FCR more than the same temperature deviation in Week 1. "
            "What biological differences between a 7-day chick and a 35-day broiler explain this?"),
        6: ("Looking back over 6 weeks: which single management decision had the greatest "
            "cumulative impact on your final welfare score and profit? Why?"),
    }

    return {
        "well_done":       well_done,
        "tradeoffs":       tradeoffs,
        "warnings":        warnings,
        "principle_title": principle_title,
        "principle_text":  principle_text,
        "reflection":      reflections[week],
    }


# ============================================================
# SECTION 9: SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    """Initialise all session state keys on first load."""
    defaults = {
        "current_week":         1,
        "week_history":         [],
        "game_over":            False,
        "last_results":         None,
        "last_feedback":        None,
        # Delayed-consequence trackers
        "stress_index":          0.0,  # 0–0.5; accumulates each week
        "wet_litter_weeks":      0,    # count of weeks with litter moisture > 30 %
        "high_ammonia_weeks":    0,    # count of weeks with ammonia > 25 ppm
        "cumulative_birds_lost": 0.0,  # running sum of weekly mortality %
        "ammonia_carryover":     0.0,  # previous week's NH3 level that persists
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ============================================================
# SECTION 10: UI — HEADER
# ============================================================

def render_header():
    """App title, description, and week progress bar."""
    st.title("🐔 Broiler House Manager  v2")
    st.markdown(
        "Manage a broiler flock from placement to market weight over **6 weeks**. "
        "Adjust temperature, ventilation, nutrition, lighting, and stocking density. "
        "Litter moisture and ammonia are **calculated** from your decisions — not directly controlled."
    )
    st.divider()

    week = st.session_state.current_week

    if not st.session_state.game_over:
        phase = "Starter (brooding)" if week <= 2 else ("Grower" if week <= 4 else "Finisher")
        opt_temp = OPTIMAL_TEMP[week]
        st.markdown(
            f"### Week {week} of {WEEKS} — {phase} phase  "
            f"| Target temperature: **{opt_temp}°F**"
        )
        st.progress(
            (week - 1) / WEEKS,
            text=f"{'Week ' + str(week-1) + ' complete · ' if week > 1 else ''}Managing Week {week} now"
        )

        # Show cumulative stress context after Week 1
        if st.session_state.stress_index > 0.05:
            si = st.session_state.stress_index
            color = "🟡" if si < 0.2 else "🔴"
            st.caption(
                f"{color} Cumulative flock stress index: **{si:.2f}** "
                f"(wet-litter weeks: {st.session_state.wet_litter_weeks}, "
                f"high-ammonia weeks: {st.session_state.high_ammonia_weeks})"
            )
    else:
        st.markdown("### Production Complete — Final Summary")
        st.progress(1.0, text="All 6 weeks complete!")


# ============================================================
# SECTION 11: UI — INPUT SLIDERS
# ============================================================

def render_input_sliders(week):
    """
    Render the 8 management input sliders for the current week.
    Litter moisture is NO LONGER a slider — it is calculated.
    Returns a dict of the current values.
    """
    opt_temp = OPTIMAL_TEMP[week]

    st.subheader(f"Week {week} Management Decisions")
    st.markdown(
        "Adjust the sliders below, then click **Submit Week** to see results. "
        "Litter moisture and ammonia will be **calculated** from your inputs."
    )

    col1, col2 = st.columns(2)

    with col1:
        temp = st.slider(
            "🌡️ House Temperature (°F)",
            min_value=60, max_value=100,
            value=st.session_state.get(f"temp_w{week}", 60),
            key=f"temp_w{week}",
            help="Age-appropriate temperature decreases by ~3°F/week as birds feather out. "
                 "A temperature right for Week 1 can cause heat stress in Week 5–6.")

        humidity = st.slider(
            "💧 Relative Humidity (%)",
            min_value=30, max_value=90,
            value=st.session_state.get(f"hum_w{week}", 30),
            key=f"hum_w{week}",
            help="High humidity limits litter evaporation and amplifies heat stress. "
                 "Low humidity dries respiratory mucosa.")

        ventilation = st.slider(
            "🌬️ Ventilation Rate (1 = minimal, 10 = maximum)",
            min_value=1, max_value=10,
            value=st.session_state.get(f"vent_w{week}", 1),
            key=f"vent_w{week}",
            help="Ventilation removes ammonia, CO₂, and moisture — but also removes heat. "
                 "The ideal rate increases each week as metabolic heat and ammonia production grow.")

        stocking_density = st.slider(
            "🐓 Stocking Density (birds / m²)",
            min_value=10, max_value=40,
            value=st.session_state.get(f"den_w{week}", 10),
            key=f"den_w{week}",
            help="Industry range: 25–33 birds/m². "
                 "Drives welfare score, litter quality, ammonia, and economic output.")

    with col2:
        crude_protein = st.slider(
            "🧬 Crude Protein (%)",
            min_value=14, max_value=26,
            value=st.session_state.get(f"cp_w{week}", 14),
            key=f"cp_w{week}",
            help="Too high → excess uric acid → wet litter → higher ammonia. "
                 "Too low → amino acid deficiency → poor growth + weak immunity.")

        me_kcal = st.slider(
            "⚡ Metabolizable Energy (kcal / kg)",
            min_value=2700, max_value=3300, step=25,
            value=st.session_state.get(f"me_w{week}", 2700),
            key=f"me_w{week}",
            help="Energy drives growth rate. Below optimal, amino acids are burned as fuel "
                 "rather than incorporated into muscle. Higher-energy diets cost more.")

        light_hours = st.slider(
            "💡 Light Hours (h / day)",
            min_value=8, max_value=23,
            value=st.session_state.get(f"lh_w{week}", 8),
            key=f"lh_w{week}",
            help="More hours = more feeding time; > 20 h causes sleep deprivation, "
                 "elevated stress hormones, and leg problems.")

        light_lux = st.slider(
            "🔆 Light Intensity (lux)",
            min_value=5, max_value=50,
            value=st.session_state.get(f"lux_w{week}", 5),
            key=f"lux_w{week}",
            help="High intensity (> 30 lux) increases activity, aggression, and fearfulness. "
                 "Very low intensity (< 10 lux) prevents birds from locating feed and water.")

    return {
        "temp":             temp,
        "humidity":         humidity,
        "ventilation":      ventilation,
        "stocking_density": stocking_density,
        "crude_protein":    crude_protein,
        "me_kcal":          me_kcal,
        "light_hours":      light_hours,
        "light_lux":        light_lux,
    }


# ============================================================
# SECTION 12: UI — RESULTS DISPLAY
# ============================================================

def _risk_icon(label):
    """Return a colour dot for risk/stress labels."""
    return {"Low": "🟢", "Moderate": "🟡", "High": "🔴",
            "None": "🟢", "Mild": "🟡", "Moderate": "🟡",
            "Severe": "🔴"}.get(label, "⚪")


def render_results(outputs, feedback, week):
    """
    Display the weekly results: calculated environment, bird performance,
    economics, student feedback, biological principle, and reflection question.
    """
    st.divider()
    st.subheader(f"📊 Week {week} Results")

    # ── Row 1: Calculated environment ────────────────────────
    st.markdown("**🏠 Calculated House Environment**")
    c1, c2, c3, c4 = st.columns(4)

    lm = outputs["litter_moisture"]
    lm_icon = "🟢" if lm < 25 else ("🟡" if lm < 35 else "🔴")
    with c1:
        st.metric("Litter Moisture", f"{lm_icon} {lm:.0f} %",
                  help="Calculated from your ventilation, humidity, density, CP, and temperature.")

    nh3 = outputs["ammonia_ppm"]
    nh3_icon = "🟢" if nh3 < 10 else ("🟡" if nh3 < 25 else "🔴")
    with c2:
        st.metric("Ammonia", f"{nh3_icon} {nh3:.0f} ppm",
                  help="Safe: < 10 ppm. Dangerous: > 25 ppm.")

    hs = outputs["heat_stress"]
    with c3:
        st.metric("Heat Stress", f"{_risk_icon(hs)} {hs}")

    fpd = outputs["fpd_risk"]
    with c4:
        st.metric("Footpad Dermatitis Risk", f"{_risk_icon(fpd)} {fpd}",
                  help="Driven by litter moisture history. Develops progressively.")

    # ── Row 2: Bird performance ───────────────────────────────
    st.markdown("**🐔 Bird Performance**")
    c5, c6, c7, c8 = st.columns(4)

    with c5:
        target = TARGET_GAIN[week]
        st.metric("Weekly Weight Gain", f"{outputs['gain_kg']:.3f} kg / bird",
                  delta=f"{outputs['gain_pct']:.0f} % of target ({target:.2f} kg)",
                  delta_color="normal")
    with c6:
        st.metric("FCR", f"{outputs['fcr']:.2f}",
                  help="Feed Conversion Ratio: kg feed per kg gain. Lower = better.")
    with c7:
        mort_delta = outputs["mortality"] - 0.4
        st.metric("Mortality Risk", f"{outputs['mortality']:.2f} %",
                  delta=f"{mort_delta:+.2f} % vs. baseline",
                  delta_color="inverse")
    with c8:
        st.metric("Welfare Score", f"{outputs['welfare']:.0f} / 100")

    # ── Row 3: Nutrition scores ───────────────────────────────
    st.markdown("**🌽 Nutrition Balance**")
    c9, c10 = st.columns([1, 3])
    with c9:
        pe = outputs["pe_balance"]
        pe_icon = "🟢" if pe >= 80 else ("🟡" if pe >= 60 else "🔴")
        st.metric("Protein–Energy Balance", f"{pe_icon} {pe:.0f} / 100",
                  help="100 = CP and ME perfectly matched to phase requirements.")

    # ── Row 4: Economics ──────────────────────────────────────
    st.markdown("**💰 Weekly Economics (per 1,000 initial birds)**")
    ca, cb, cc, cd = st.columns(4)
    with ca:
        st.metric("Revenue", f"${outputs['revenue']:.0f}")
    with cb:
        st.metric("Feed Cost", f"${outputs['feed_cost']:.0f}")
    with cc:
        st.metric("Energy Cost", f"${outputs['energy_cost']:.0f}")
    with cd:
        profit = outputs["profit"]
        st.metric("Net Profit", f"${profit:.0f}",
                  delta=f"{'profit' if profit >= 0 else 'loss'}",
                  delta_color="normal" if profit >= 0 else "inverse")

    # ── Feedback sections ─────────────────────────────────────
    st.divider()
    st.subheader("🔬 Learning Feedback")

    # Errors and warnings appear inline (most important — shown first)
    errors   = [m for sev, m in feedback["warnings"] if sev == "error"]
    cautions = [m for sev, m in feedback["warnings"] if sev == "warning"]
    for msg in errors:
        st.error(msg)
    for msg in cautions:
        st.warning(msg)

    col_a, col_b = st.columns(2)

    with col_a:
        if feedback["well_done"]:
            with st.expander("✅ What you did well this week", expanded=True):
                for item in feedback["well_done"]:
                    st.success(f"✅ {item}")
        else:
            st.info("No standout positive conditions this week — review the warnings above.")

    with col_b:
        if feedback["tradeoffs"]:
            with st.expander("⚖️ Tradeoffs your decisions created", expanded=True):
                for t in feedback["tradeoffs"]:
                    st.info(f"⚖️ {t}")

    # Biological principle — always shown
    st.divider()
    with st.expander(
            f"📚 Biological Principle (Week {week}): {feedback['principle_title']}",
            expanded=True):
        st.markdown(feedback["principle_text"])

    # Reflection question
    st.info(f"🤔 **Reflection question:** {feedback['reflection']}")


# ============================================================
# SECTION 13: UI — CHARTS
# ============================================================

def render_charts(week_history):
    """
    Render 4 Altair line charts once at least 2 weeks are complete.
    Charts: Growth %, FCR, Ammonia (ppm), Welfare Score.
    """
    if len(week_history) < 2:
        return

    st.divider()
    st.subheader("📈 Performance Trends")

    df = pd.DataFrame([
        {
            "Week":           e["week"],
            "Growth (% target)": e["outputs"]["gain_pct"],
            "FCR":            e["outputs"]["fcr"],
            "Ammonia (ppm)":  e["outputs"]["ammonia_ppm"],
            "Welfare Score":  e["outputs"]["welfare"],
            "Mortality (%)":  e["outputs"]["mortality"],
            "Profit ($)":     e["outputs"]["profit"],
        }
        for e in week_history
    ])

    def line_chart(y_col, y_label, color, y_min=None, y_max=None):
        y_scale = alt.Scale(domain=[y_min, y_max]) if y_min is not None else alt.Undefined
        return (
            alt.Chart(df)
            .mark_line(point=True, strokeWidth=2, color=color)
            .encode(
                x=alt.X("Week:O", title="Week", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{y_col}:Q", title=y_label, scale=y_scale),
                tooltip=["Week:O", alt.Tooltip(f"{y_col}:Q", title=y_label)],
            )
            .properties(title=y_label, height=200)
        )

    ca, cb = st.columns(2)
    cc, cd = st.columns(2)

    with ca:
        st.altair_chart(line_chart("Growth (% target)", "Growth (% of Target)",
                                   "#2a9d8f", 0, 110), use_container_width=True)
    with cb:
        st.altair_chart(line_chart("FCR", "Feed Conversion Ratio",
                                   "#e76f51", 1.3, 2.8), use_container_width=True)
    with cc:
        st.altair_chart(line_chart("Ammonia (ppm)", "Ammonia (ppm)",
                                   "#e9c46a", 0, 60), use_container_width=True)
    with cd:
        st.altair_chart(line_chart("Welfare Score", "Welfare Score (0–100)",
                                   "#457b9d", 0, 100), use_container_width=True)


# ============================================================
# SECTION 14: FINAL SUMMARY AND GRADE
# ============================================================

def compute_grade(week_history):
    """
    Letter grade (A–F) from four equally-weighted pillars:
      welfare, mortality (inverted), growth %, profit.
    Calibrated so good commercial management earns a B and optimal earns an A.
    """
    welfare_avg  = sum(e["outputs"]["welfare"]   for e in week_history) / len(week_history)
    mort_avg     = sum(e["outputs"]["mortality"]  for e in week_history) / len(week_history)
    gain_pct_avg = sum(e["outputs"]["gain_pct"]   for e in week_history) / len(week_history)
    profit_total = sum(e["outputs"]["profit"]     for e in week_history)

    mort_score   = clamp((1 - mort_avg / 10) * 100, 0, 100)
    profit_score = clamp(profit_total / 800 * 100, 0, 100)   # $800 total = benchmark excellent

    combined = (welfare_avg * 0.25 + mort_score * 0.25
                + gain_pct_avg * 0.25 + profit_score * 0.25)

    if combined >= 88:   grade = "A"
    elif combined >= 76: grade = "B"
    elif combined >= 64: grade = "C"
    elif combined >= 52: grade = "D"
    else:                grade = "F"

    return grade, combined, welfare_avg, mort_avg, gain_pct_avg, profit_total


def render_final_summary(week_history):
    """End-of-game screen: grade, summary table, charts, restart."""
    grade, score, welfare_avg, mort_avg, gain_avg, profit_total = compute_grade(week_history)

    grade_color = {"A": "#2dc653", "B": "#80cc28", "C": "#f5c518",
                   "D": "#f28c28", "F": "#e63946"}[grade]
    grade_msg   = {
        "A": "Outstanding flock management. Excellent integration of nutrition, environment, welfare, and economics.",
        "B": "Good job. Minor improvements in 1–2 areas would push results to the top tier.",
        "C": "Average performance. Several management decisions had compounding negative effects.",
        "D": "Below average. Significant welfare, health, or nutrition issues limited outcomes.",
        "F": "Poor outcome. The flock experienced serious and preventable stress across multiple dimensions.",
    }[grade]

    st.subheader("🏁 6-Week Production Summary")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"<div style='text-align:center'>"
            f"<p style='font-size:0.9em; color:gray; margin-bottom:0'>Overall Grade</p>"
            f"<p style='font-size:4em; font-weight:bold; color:{grade_color}; margin:0'>{grade}</p>"
            f"<p style='color:gray; font-size:0.85em'>Score: {score:.1f} / 100</p>"
            f"</div>", unsafe_allow_html=True)
    with col2:
        st.metric("Avg. Welfare Score", f"{welfare_avg:.1f} / 100")
    with col3:
        st.metric("Avg. Mortality / Week", f"{mort_avg:.2f} %")
    with col4:
        st.metric("6-Week Total Profit", f"${profit_total:.0f} / 1,000 birds")

    st.info(grade_msg)

    # Week-by-week summary table
    st.subheader("Week-by-Week Summary")
    rows = []
    for e in week_history:
        o = e["outputs"]
        rows.append({
            "Week":        e["week"],
            "Temp (°F)":   e["inputs"]["temp"],
            "CP (%)":      e["inputs"]["crude_protein"],
            "Litter Moist.": f"{o['litter_moisture']:.0f} %",
            "NH₃ (ppm)":   f"{o['ammonia_ppm']:.0f}",
            "Growth %":    f"{o['gain_pct']:.0f} %",
            "FCR":         f"{o['fcr']:.2f}",
            "Welfare":     f"{o['welfare']:.0f}",
            "Mortality":   f"{o['mortality']:.2f} %",
            "Profit ($)":  f"${o['profit']:.0f}",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Week"), use_container_width=True)

    render_charts(week_history)

    st.divider()
    if st.button("🔄 Restart Game", type="primary"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ============================================================
# SECTION 15: MAIN APP ENTRY POINT
# ============================================================

def main():
    init_session_state()
    render_header()

    # ── Game over: show final summary and stop ────────────────
    if st.session_state.game_over:
        render_final_summary(st.session_state.week_history)
        return

    week = st.session_state.current_week

    # ── Weekly input sliders ──────────────────────────────────
    inputs = render_input_sliders(week)

    st.markdown("")

    # ── Submit button ─────────────────────────────────────────
    if st.button(f"✅ Submit Week {week}", type="primary", use_container_width=True):
        outputs = calculate_all_outputs(
            week=week,
            temp=inputs["temp"],
            humidity=inputs["humidity"],
            ventilation=inputs["ventilation"],
            stocking_density=inputs["stocking_density"],
            crude_protein=inputs["crude_protein"],
            me_kcal=inputs["me_kcal"],
            light_hours=inputs["light_hours"],
            light_lux=inputs["light_lux"],
            stress_index=st.session_state.stress_index,
            wet_litter_weeks=st.session_state.wet_litter_weeks,
            high_ammonia_weeks=st.session_state.high_ammonia_weeks,
            cumulative_birds_lost=st.session_state.cumulative_birds_lost,
            ammonia_carryover=st.session_state.ammonia_carryover,
        )
        feedback = generate_weekly_feedback(
            week=week,
            inputs=inputs,
            outputs=outputs,
            stress_index=st.session_state.stress_index,
            wet_litter_weeks=st.session_state.wet_litter_weeks,
            high_ammonia_weeks=st.session_state.high_ammonia_weeks,
        )

        # Persist results so they survive Streamlit reruns triggered by slider movement
        st.session_state.last_results  = outputs
        st.session_state.last_feedback = feedback
        st.session_state.last_week_num = week

        # Update delayed-consequence trackers BEFORE advancing the week counter
        update_cumulative_state(week, outputs, inputs)

        st.session_state.week_history.append({
            "week":    week,
            "inputs":  dict(inputs),
            "outputs": dict(outputs),
        })

        if week >= WEEKS:
            st.session_state.game_over = True
        else:
            st.session_state.current_week = week + 1

        st.rerun()

    # ── Persist last week's results across reruns ─────────────
    if st.session_state.last_results and st.session_state.week_history:
        last_week_num = st.session_state.get("last_week_num",
                        st.session_state.week_history[-1]["week"])
        st.markdown(f"#### Results from Week {last_week_num}")
        render_results(
            st.session_state.last_results,
            st.session_state.last_feedback,
            last_week_num,
        )

    # ── Charts (appear after ≥ 2 weeks completed) ─────────────
    render_charts(st.session_state.week_history)


if __name__ == "__main__":
    main()
