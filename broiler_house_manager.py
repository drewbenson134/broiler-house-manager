"""
Broiler House Manager — Educational Simulation Game
====================================================
A Streamlit app that simulates commercial broiler chicken production
over 6 weeks. Players adjust environmental and management variables
each week and receive biologically accurate feedback on their decisions.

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

# Total number of production weeks in the simulation
WEEKS = 6

# Optimal house temperature (°F) for each week of bird age.
# Young chicks need ~90°F and cannot self-regulate body heat.
# The optimal drops ~3°F per week as birds feather out.
OPTIMAL_TEMP = {1: 90, 2: 87, 3: 84, 4: 81, 5: 78, 6: 75}

# Relative humidity sweet spot (%)
HUMIDITY_OPTIMAL = (50, 65)

# Daily light hours sweet spot for broiler growth
LIGHT_OPTIMAL = (16, 18)

# Slider ranges — (min, max, default) per variable.
# Defaults are set to near-optimal values so new players start reasonably.
SLIDER_DEFAULTS = {
    "temp":             (65, 100, 90),   # °F
    "humidity":         (30,  90, 55),   # %
    "ventilation":      ( 1,  10,  5),   # 1–10 scale
    "litter_moisture":  (10,  50, 25),   # %
    "stocking_density": (10,  40, 25),   # birds/m²
    "feed_quality":     ( 1,  10,  7),   # 1–10 scale
    "lighting":         ( 8,  23, 17),   # hours of light/day
}

# ============================================================
# SECTION 3: HELPER — CLAMP
# ============================================================

def clamp(value, lo, hi):
    """Restrict a number to the range [lo, hi]."""
    return max(lo, min(hi, value))


# ============================================================
# SECTION 4: CALCULATION FUNCTIONS
# ============================================================

def calc_bird_comfort(week, temp, humidity, litter_moisture, stocking_density):
    """
    Bird Comfort Score (0–100).

    Penalizes deviations from age-appropriate temperature, humidity
    outside the optimal band, wet litter, and high stocking density.
    """
    temp_opt = OPTIMAL_TEMP[week]
    temp_dev = abs(temp - temp_opt)

    # Cold stress is more dangerous than heat stress for young chicks
    # because they cannot yet thermoregulate effectively.
    if week <= 2 and temp < temp_opt:
        temp_penalty = clamp(temp_dev * 6, 0, 40)
    else:
        temp_penalty = clamp(temp_dev * 4, 0, 40)

    # Humidity outside 50–65 % hurts respiratory health and litter quality.
    if humidity < HUMIDITY_OPTIMAL[0]:
        humidity_penalty = clamp((HUMIDITY_OPTIMAL[0] - humidity) * 0.8, 0, 30)
    elif humidity > HUMIDITY_OPTIMAL[1]:
        humidity_penalty = clamp((humidity - HUMIDITY_OPTIMAL[1]) * 1.0, 0, 30)
    else:
        humidity_penalty = 0.0

    # Wet litter harbors bacteria and produces ammonia.
    litter_penalty = clamp((litter_moisture - 25) * 0.5, 0, 15)

    # Crowding prevents birds from reaching feed/water and increases aggression.
    density_penalty = clamp((stocking_density - 30) * 0.5, 0, 15)

    comfort = 100 - temp_penalty - humidity_penalty - litter_penalty - density_penalty
    return clamp(comfort, 0, 100)


def calc_ammonia_risk(litter_moisture, ventilation, stocking_density, humidity):
    """
    Ammonia Risk: 'Low', 'Medium', or 'High'.

    Ammonia is produced by bacterial decomposition of uric acid in litter.
    High moisture, poor ventilation, and dense flocks all increase ammonia.
    """
    score = (
        (litter_moisture - 15) * 0.5
        + max(0, stocking_density - 20) * 0.3
        + max(0, 5 - ventilation) * 3.0
    )

    if score < 15:
        return "Low"
    elif score < 30:
        return "Medium"
    else:
        return "High"


def calc_growth_score(feed_quality, lighting, comfort_score, ammonia_risk):
    """
    Growth Score (0–100).

    Growth is maximized by good feed, adequate light for feeding time,
    comfortable conditions, and low ammonia exposure.
    """
    feed_component = feed_quality * 5  # 0–50 pts from feed quality

    # Broilers need roughly 16–18 h of light to eat enough; more causes sleep deprivation.
    if lighting < LIGHT_OPTIMAL[0]:
        light_penalty = clamp((LIGHT_OPTIMAL[0] - lighting) * 3, 0, 20)
    elif lighting > LIGHT_OPTIMAL[1]:
        light_penalty = clamp((lighting - LIGHT_OPTIMAL[1]) * 2, 0, 20)
    else:
        light_penalty = 0

    ammonia_penalty = {"Low": 0, "Medium": 8, "High": 20}[ammonia_risk]

    comfort_component = comfort_score * 0.3  # 0–30 pts from overall comfort

    growth = feed_component + comfort_component - light_penalty - ammonia_penalty
    return clamp(growth, 0, 100)


def calc_fcr(feed_quality, comfort_score, ammonia_risk, stocking_density):
    """
    Feed Conversion Ratio (1.4–2.5). Lower FCR = less feed per kg of gain = better.

    Efficient birds in good conditions convert feed well;
    stressed birds burn calories maintaining body temperature and fighting disease.
    """
    ammonia_pen = {"Low": 0.0, "Medium": 0.1, "High": 0.2}[ammonia_risk]
    density_pen = max(0, (stocking_density - 30) * 0.01)

    fcr = (
        2.5
        - (feed_quality - 1) / 9 * 0.6   # better feed → lower FCR
        - comfort_score / 100 * 0.3       # more comfort → lower FCR
        + ammonia_pen
        + density_pen
    )
    return round(clamp(fcr, 1.4, 2.5), 2)


def calc_mortality_risk(week, temp, stocking_density, ammonia_risk, litter_moisture):
    """
    Weekly Mortality Risk (%). Typical commercial flocks see 0.3–0.5 %/week.
    Extremes in temperature, density, and air quality can spike this dramatically.
    """
    base = 0.5
    temp_opt = OPTIMAL_TEMP[week]
    temp_dev = abs(temp - temp_opt)

    # Nonlinear: small deviations are tolerated; large ones are lethal.
    temp_mortality = (temp_dev / 10) ** 2 * 2.0

    # Density crowding stresses birds and spreads disease rapidly.
    density_mortality = max(0, ((stocking_density - 25) / 15) ** 2 * 1.5)

    ammonia_mortality = {"Low": 0.0, "Medium": 0.5, "High": 1.5}[ammonia_risk]

    # Very wet litter leads to systemic infections via hock and footpad lesions.
    litter_mortality = max(0, (litter_moisture - 30) * 0.05)

    mortality = base + temp_mortality + density_mortality + ammonia_mortality + litter_mortality
    return round(clamp(mortality, 0.1, 10.0), 2)


def calc_welfare_score(comfort_score, ammonia_risk, stocking_density):
    """
    Animal Welfare Score (0–100).

    Integrates physical comfort, air quality, and space allowance.
    Comfort is the primary driver (0–100); density and ammonia apply penalties.
    High density is especially penalized because EU/industry benchmarks
    tie welfare closely to space per bird.
    """
    # Comfort is the foundation — a perfectly managed environment scores 100.
    comfort_contribution = comfort_score  # 0–100 pts

    # Density penalty ramps up above 20 birds/m²; max 50-pt penalty at 40 birds/m².
    density_penalty = clamp(((stocking_density - 20) / 20) * 50, 0, 50)

    ammonia_pen = {"Low": 0, "Medium": 15, "High": 40}[ammonia_risk]

    welfare = comfort_contribution - density_penalty - ammonia_pen
    return clamp(welfare, 0, 100)


def calc_profit(growth_score, fcr, mortality_risk):
    """
    Estimated Profit ($ per 1,000 birds for the week).

    Higher growth → more saleable weight.
    Lower FCR → less feed cost.
    Lower mortality → more birds survive to market.
    Typical profitable range: $100–$350 in a given week.
    """
    profit = growth_score * 1.5 + (2.5 - fcr) * 80 - mortality_risk * 15
    return round(clamp(profit, -100, 400), 2)


def calculate_all_outputs(week, temp, humidity, ventilation,
                          litter_moisture, stocking_density,
                          feed_quality, lighting):
    """
    Master calculation function. Runs all outputs in the correct dependency order
    (comfort and ammonia_risk are needed by several downstream calculations).

    Returns a dict with keys:
        comfort, ammonia_risk, growth, fcr, mortality, welfare, profit
    """
    comfort = calc_bird_comfort(week, temp, humidity, litter_moisture, stocking_density)
    ammonia = calc_ammonia_risk(litter_moisture, ventilation, stocking_density, humidity)
    growth  = calc_growth_score(feed_quality, lighting, comfort, ammonia)
    fcr     = calc_fcr(feed_quality, comfort, ammonia, stocking_density)
    mort    = calc_mortality_risk(week, temp, stocking_density, ammonia, litter_moisture)
    welfare = calc_welfare_score(comfort, ammonia, stocking_density)
    profit  = calc_profit(growth, fcr, mort)

    return {
        "comfort":     round(comfort, 1),
        "ammonia":     ammonia,
        "growth":      round(growth, 1),
        "fcr":         fcr,
        "mortality":   mort,
        "welfare":     round(welfare, 1),
        "profit":      profit,
    }


# ============================================================
# SECTION 5: BIOLOGICAL FEEDBACK FUNCTIONS
# ============================================================
# Each function returns a list of (severity, message) tuples.
# severity is one of: "good", "warning", "error"
# These are aggregated by get_all_feedback() and displayed after each week.

def feedback_temperature(week, temp):
    msgs = []
    opt = OPTIMAL_TEMP[week]
    dev = temp - opt

    if week <= 2 and temp < 88:
        msgs.append(("error",
            f"🚨 Cold stress detected (Week {week}, {temp}°F). Chicks under 2 weeks "
            "cannot thermoregulate. Below 88°F causes huddling, reduced feed intake, "
            "and elevated mortality. They will pile on top of each other, risking smothering."))
    elif week <= 2 and temp < 84:
        msgs.append(("error",
            f"🚨 Severe chilling (Week {week}, {temp}°F). Young chicks exposed to "
            "temperatures this low face acute hypothermia. Mortality will spike significantly."))

    if week >= 4 and temp > 85:
        msgs.append(("warning",
            f"⚠️ Heat stress risk (Week {week}, {temp}°F). Birds older than 3 weeks need "
            "cooler environments as their metabolic rate increases. Excess heat suppresses "
            "feed intake, growth, and immune function."))

    if temp > 95:
        msgs.append(("error",
            f"🚨 Dangerous heat ({temp}°F). Birds will pant heavily (open-mouth breathing), "
            "experience respiratory alkalosis, and face heat stroke. This temperature can "
            "cause mass mortality within hours."))

    if abs(dev) <= 2:
        msgs.append(("good",
            f"✅ Temperature is optimal for Week {week} ({temp}°F, target {opt}°F). "
            "Birds are in their thermoneutral zone — energy is directed toward growth "
            "rather than temperature regulation."))

    return msgs


def feedback_humidity(humidity):
    msgs = []

    if humidity < 40:
        msgs.append(("warning",
            f"⚠️ Very low humidity ({humidity}%). Dry air desiccates the birds' respiratory "
            "mucosa, impairing the ciliary escalator that clears pathogens. Dust levels rise, "
            "increasing risk of chronic respiratory disease."))
    elif humidity > 70:
        msgs.append(("warning",
            f"⚠️ High humidity ({humidity}%). Evaporative cooling becomes ineffective, "
            "heat stress worsens, and litter retains more moisture — creating ideal "
            "conditions for ammonia-producing bacteria and coccidiosis."))
    elif HUMIDITY_OPTIMAL[0] <= humidity <= HUMIDITY_OPTIMAL[1]:
        msgs.append(("good",
            f"✅ Humidity is in the optimal range ({humidity}%, target 50–65%). "
            "Respiratory health is supported and litter moisture is easier to manage."))

    return msgs


def feedback_ventilation(week, temp, ventilation):
    msgs = []
    opt = OPTIMAL_TEMP[week]

    if ventilation < 3:
        msgs.append(("error",
            f"🚨 Critically low ventilation (rate: {ventilation}/10). Ammonia and CO₂ "
            "are accumulating. Chronic ammonia above 25 ppm destroys respiratory cilia, "
            "causing airsacculitis and corneal damage (blindness). Birds cannot escape "
            "the contaminated air."))

    if ventilation >= 8 and week == 1:
        msgs.append(("warning",
            "⚠️ High ventilation rate in Week 1. Young chicks are highly susceptible to "
            "drafts and chilling. Use minimum ventilation with careful heat supplementation "
            "during the brooding phase."))

    if ventilation >= 7 and temp < (opt - 3):
        msgs.append(("warning",
            f"⚠️ High ventilation ({ventilation}/10) is removing heat faster than the "
            f"house can maintain target temperature ({opt}°F). Consider reducing ventilation "
            "or increasing heater output to prevent cold stress."))

    if 4 <= ventilation <= 7 and week > 1:
        msgs.append(("good",
            f"✅ Ventilation rate ({ventilation}/10) is providing good air exchange without "
            "excessive heat loss. This balance helps control ammonia while maintaining "
            "bird comfort."))

    return msgs


def feedback_litter(litter_moisture, ventilation):
    msgs = []

    if litter_moisture > 40:
        msgs.append(("error",
            f"🚨 Critically wet litter ({litter_moisture}%). Birds are walking in soaked "
            "substrate. Footpad dermatitis (painful ulcers on the foot pads) and hock burn "
            "will be widespread. Systemic infections from skin lesions significantly increase "
            "mortality."))
    elif litter_moisture > 35 and ventilation < 4:
        msgs.append(("error",
            f"🚨 Wet litter ({litter_moisture}%) combined with poor ventilation (rate: "
            f"{ventilation}/10) creates an ammonia crisis. Bacterial decomposition of "
            "uric acid is generating dangerous levels of NH₃, causing respiratory damage "
            "and footpad dermatitis."))
    elif litter_moisture > 30:
        msgs.append(("warning",
            f"⚠️ Elevated litter moisture ({litter_moisture}%). Increase ventilation and "
            "check drinker lines for leaks. Wet spots allow Clostridium growth and "
            "coccidial oocyst sporulation."))

    if litter_moisture < 20:
        msgs.append(("good",
            f"✅ Dry litter ({litter_moisture}%). While this raises dust slightly, dry "
            "litter dramatically reduces ammonia production and footpad lesions. "
            "This is the preferred condition for respiratory and leg health."))

    return msgs


def feedback_stocking(stocking_density):
    msgs = []

    if stocking_density > 35:
        msgs.append(("error",
            f"🚨 Critically high stocking density ({stocking_density} birds/m²). "
            "Birds cannot simultaneously access feeders and drinkers. Dominant birds "
            "exclude weaker ones, causing uneven flock development, increased "
            "aggression, and dramatically elevated mortality."))
    elif stocking_density > 30:
        msgs.append(("warning",
            f"⚠️ High stocking density ({stocking_density} birds/m²). Research consistently "
            "shows density above 30 birds/m² significantly increases leg disorders, "
            "footpad lesions, and mortality. Many welfare certification programs "
            "require ≤ 30 birds/m²."))
    elif stocking_density <= 20:
        msgs.append(("good",
            f"✅ Low stocking density ({stocking_density} birds/m²) provides ample space "
            "for feeding, drinking, and natural behaviors like dust-bathing. "
            "This is well within welfare certification standards."))

    return msgs


def feedback_feed(week, feed_quality):
    msgs = []

    if feed_quality < 4 and week <= 2:
        msgs.append(("error",
            f"🚨 Poor starter feed quality (score: {feed_quality}/10) during the critical "
            "brooding phase. Early nutrition deficiencies — especially in methionine, "
            "lysine, and phosphorus — have permanent effects on skeletal development "
            "and immune system priming. These birds will underperform for life."))
    elif feed_quality < 4:
        msgs.append(("warning",
            f"⚠️ Low feed quality (score: {feed_quality}/10). Amino acid and energy "
            "deficiencies reduce muscle deposition efficiency. FCR will worsen and "
            "birds will be more susceptible to necrotic enteritis and coccidiosis."))

    if feed_quality >= 8:
        msgs.append(("good",
            f"✅ High-quality feed (score: {feed_quality}/10). Balanced amino acid profiles "
            "and energy density are supporting efficient nutrient utilization. "
            "Expect improved FCR, growth rate, and breast meat yield."))

    return msgs


def feedback_lighting(lighting):
    msgs = []

    if lighting == 23:
        msgs.append(("error",
            "🚨 Near-continuous lighting (23 h/day). Broilers under constant light "
            "develop chronic sleep deprivation, elevated corticosterone (stress hormone), "
            "and impaired leg development. This is strongly associated with Sudden Death "
            "Syndrome in fast-growing lines."))
    elif lighting > 20:
        msgs.append(("warning",
            f"⚠️ Extended photoperiod ({lighting} h/day). While extra light increases "
            "feeding time short-term, birds denied adequate dark rest periods develop "
            "tibial dyschondroplasia (leg cartilage disorder) and show elevated "
            "cardiac stress."))
    elif lighting < 14:
        msgs.append(("warning",
            f"⚠️ Insufficient lighting ({lighting} h/day). Broilers need adequate light "
            "to locate feed and water. Below 14 hours significantly reduces daily "
            "feed intake and slows weekly weight gain."))
    elif LIGHT_OPTIMAL[0] <= lighting <= LIGHT_OPTIMAL[1]:
        msgs.append(("good",
            f"✅ Optimal photoperiod ({lighting} h/day). Birds have ample feeding time "
            "while retaining a dark rest period. This balance supports leg health, "
            "reduces Sudden Death Syndrome, and maintains immune function."))

    return msgs


def feedback_ammonia(ammonia_risk):
    msgs = []

    if ammonia_risk == "High":
        msgs.append(("error",
            "🚨 High ammonia risk this week. Concentrations above 50 ppm irreversibly "
            "damage the respiratory cilia that clear pathogens from airways. Birds "
            "become highly susceptible to Newcastle disease, Infectious Bronchitis, "
            "and Mycoplasma — all of which compound mortality and FCR losses."))

    return msgs


def get_all_feedback(week, temp, humidity, ventilation,
                     litter_moisture, stocking_density,
                     feed_quality, lighting, ammonia_risk):
    """Aggregate all feedback messages into a single list of (severity, text) tuples."""
    all_msgs = []
    all_msgs += feedback_temperature(week, temp)
    all_msgs += feedback_humidity(humidity)
    all_msgs += feedback_ventilation(week, temp, ventilation)
    all_msgs += feedback_litter(litter_moisture, ventilation)
    all_msgs += feedback_stocking(stocking_density)
    all_msgs += feedback_feed(week, feed_quality)
    all_msgs += feedback_lighting(lighting)
    all_msgs += feedback_ammonia(ammonia_risk)
    return all_msgs


# ============================================================
# SECTION 6: SESSION STATE INITIALIZATION
# ============================================================

def init_session_state():
    """Set up session state keys if they don't exist yet."""
    if "current_week" not in st.session_state:
        st.session_state.current_week = 1
    if "week_history" not in st.session_state:
        st.session_state.week_history = []
    if "game_over" not in st.session_state:
        st.session_state.game_over = False
    if "last_results" not in st.session_state:
        st.session_state.last_results = None  # outputs dict from most recent submission
    if "last_feedback" not in st.session_state:
        st.session_state.last_feedback = []   # feedback list from most recent submission


# ============================================================
# SECTION 7: UI COMPONENT FUNCTIONS
# ============================================================

def render_header():
    """Render the app title and current week progress bar."""
    st.title("🐔 Broiler House Manager")
    st.markdown(
        "Manage a broiler chicken flock from Day 1 to Market Weight (6 weeks). "
        "Adjust your house conditions each week and learn how your decisions affect "
        "bird health, welfare, growth, and profitability."
    )
    st.divider()

    week = st.session_state.current_week
    total = WEEKS

    if not st.session_state.game_over:
        st.markdown(f"### Week {week} of {total}")
        st.progress(
            (week - 1) / total,
            text=f"Week {week - 1} complete · Managing Week {week} now"
                 if week > 1 else "Starting Week 1 — brooding phase begins"
        )
    else:
        st.markdown("### Production Complete — Final Summary")
        st.progress(1.0, text="All 6 weeks complete!")


def render_input_sliders(week):
    """
    Render the 7 management input sliders for the current week.
    Uses week-keyed state keys so Streamlit doesn't carry over previous week values.
    Returns a dict of the current slider values.
    """
    opt_temp = OPTIMAL_TEMP[week]

    st.subheader(f"Week {week} Management Decisions")
    st.markdown(
        "Adjust the controls below to reflect how you want to manage the house "
        "this week. When you're ready, click **Submit Week**."
    )

    col1, col2 = st.columns(2)

    with col1:
        temp = st.slider(
            "🌡️ House Temperature (°F)",
            min_value=65, max_value=100,
            value=st.session_state.get(f"temp_w{week}", opt_temp),
            key=f"temp_w{week}",
            help=f"Target for Week {week}: ~{opt_temp}°F. Birds need progressively cooler "
                 "environments as they grow and develop feathers."
        )
        humidity = st.slider(
            "💧 Relative Humidity (%)",
            min_value=30, max_value=90,
            value=st.session_state.get(f"humidity_w{week}", 55),
            key=f"humidity_w{week}",
            help="Optimal range: 50–65%. Too high increases litter moisture; "
                 "too low dries out respiratory tissue."
        )
        ventilation = st.slider(
            "🌬️ Ventilation Rate (1=minimal, 10=maximum)",
            min_value=1, max_value=10,
            value=st.session_state.get(f"vent_w{week}", 5),
            key=f"vent_w{week}",
            help="Controls air exchange rate. Higher ventilation removes ammonia "
                 "but also removes heat. Balance is critical."
        )
        litter_moisture = st.slider(
            "🟫 Litter Moisture (%)",
            min_value=10, max_value=50,
            value=st.session_state.get(f"litter_w{week}", 25),
            key=f"litter_w{week}",
            help="Represents the % moisture content in the floor litter (wood shavings/rice hulls). "
                 "Target: under 30%. Wet litter produces ammonia and causes leg lesions."
        )

    with col2:
        stocking_density = st.slider(
            "🐓 Stocking Density (birds/m²)",
            min_value=10, max_value=40,
            value=st.session_state.get(f"density_w{week}", 25),
            key=f"density_w{week}",
            help="Number of birds per square meter of floor space. "
                 "Industry standard: 30–33 birds/m². Welfare certifications require ≤ 30."
        )
        feed_quality = st.slider(
            "🌽 Feed Quality (1=poor, 10=premium)",
            min_value=1, max_value=10,
            value=st.session_state.get(f"feed_w{week}", 7),
            key=f"feed_w{week}",
            help="Reflects amino acid balance, energy density, and pellet quality. "
                 "Higher quality feed directly improves FCR and growth rate."
        )
        lighting = st.slider(
            "💡 Lighting Program (hours of light/day)",
            min_value=8, max_value=23,
            value=st.session_state.get(f"light_w{week}", 17),
            key=f"light_w{week}",
            help="Optimal: 16–18 hours. More light = more feeding time but less sleep; "
                 "too little light = birds can't find feed."
        )

    return {
        "temp":             temp,
        "humidity":         humidity,
        "ventilation":      ventilation,
        "litter_moisture":  litter_moisture,
        "stocking_density": stocking_density,
        "feed_quality":     feed_quality,
        "lighting":         lighting,
    }


def render_results(outputs, feedback_msgs):
    """
    Display the weekly results:
      - Metric cards for all 7 outputs
      - Biological feedback grouped by severity
    """
    st.divider()
    st.subheader("📊 Week Results")

    # ── Metric Cards ──────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("🐦 Bird Comfort", f"{outputs['comfort']:.1f} / 100")
    with c2:
        st.metric("📈 Growth Score", f"{outputs['growth']:.1f} / 100")
    with c3:
        st.metric("🔄 Feed Conv. Ratio", f"{outputs['fcr']:.2f}",
                  help="Lower is better. 1.4 = excellent, 2.5 = very poor.")
    with c4:
        mort_delta = outputs["mortality"] - 0.5  # compare to 0.5% baseline
        st.metric("💀 Mortality Risk",
                  f"{outputs['mortality']:.2f} %",
                  delta=f"{mort_delta:+.2f}% vs baseline",
                  delta_color="inverse")

    c5, c6, c7 = st.columns(3)

    with c5:
        # Color-code Ammonia Risk
        ammonia = outputs["ammonia"]
        ammonia_color = {"Low": "green", "Medium": "orange", "High": "red"}[ammonia]
        st.markdown(
            f"**Ammonia Risk**<br>"
            f"<span style='color:{ammonia_color}; font-size:1.4em; font-weight:bold'>"
            f"{ammonia}</span>",
            unsafe_allow_html=True
        )
    with c6:
        st.metric("🏅 Welfare Score", f"{outputs['welfare']:.1f} / 100")
    with c7:
        st.metric("💰 Est. Profit", f"${outputs['profit']:.0f} / 1,000 birds")

    # ── Biological Feedback ──────────────────────────────────
    st.divider()
    st.subheader("🔬 Biological Feedback")

    errors   = [m for sev, m in feedback_msgs if sev == "error"]
    warnings = [m for sev, m in feedback_msgs if sev == "warning"]
    goods    = [m for sev, m in feedback_msgs if sev == "good"]

    if not feedback_msgs:
        st.info("No specific feedback this week — conditions were in normal ranges.")

    for msg in errors:
        st.error(msg)
    for msg in warnings:
        st.warning(msg)
    for msg in goods:
        st.success(msg)


def render_charts(week_history):
    """
    Render 4 line charts (FCR, Welfare, Mortality, Profit) over the weeks completed.
    Only shown after at least 2 weeks have been submitted.
    """
    if len(week_history) < 2:
        return

    st.divider()
    st.subheader("📉 Performance Over Time")

    df = pd.DataFrame([
        {
            "Week":     entry["week"],
            "FCR":      entry["outputs"]["fcr"],
            "Welfare":  entry["outputs"]["welfare"],
            "Mortality (%)": entry["outputs"]["mortality"],
            "Profit ($)": entry["outputs"]["profit"],
        }
        for entry in week_history
    ])

    def make_chart(y_col, y_label, color):
        return (
            alt.Chart(df)
            .mark_line(point=True, strokeWidth=2, color=color)
            .encode(
                x=alt.X("Week:O", title="Week", axis=alt.Axis(labelAngle=0)),
                y=alt.Y(f"{y_col}:Q", title=y_label),
                tooltip=["Week:O", alt.Tooltip(f"{y_col}:Q", title=y_label)],
            )
            .properties(title=y_label, height=200)
        )

    col_a, col_b = st.columns(2)
    col_c, col_d = st.columns(2)

    with col_a:
        st.altair_chart(
            make_chart("FCR", "Feed Conversion Ratio", "#e76f51"),
            use_container_width=True
        )
    with col_b:
        st.altair_chart(
            make_chart("Welfare", "Welfare Score", "#2a9d8f"),
            use_container_width=True
        )
    with col_c:
        st.altair_chart(
            make_chart("Mortality (%)", "Mortality Risk (%)", "#e63946"),
            use_container_width=True
        )
    with col_d:
        st.altair_chart(
            make_chart("Profit ($)", "Profit ($/1,000 birds)", "#457b9d"),
            use_container_width=True
        )


def compute_grade(week_history):
    """
    Compute an overall letter grade (A–F) from 6-week averages.
    Weights: welfare 30%, mortality 30% (inverted), profit 40% (normalized).
    """
    welfare_avg  = sum(e["outputs"]["welfare"] for e in week_history) / len(week_history)
    mort_avg     = sum(e["outputs"]["mortality"] for e in week_history) / len(week_history)
    profit_avg   = sum(e["outputs"]["profit"] for e in week_history) / len(week_history)

    # Normalize mortality: 0 % mort = 100 pts, 10 % mort = 0 pts
    mort_score = clamp((1 - mort_avg / 10) * 100, 0, 100)

    # Normalize profit: $200/1000 birds/week = 100 pts (a well-managed flock target).
    # This makes $200 the reference for "perfect" rather than the theoretical max of ~$400.
    profit_score = clamp(profit_avg / 200 * 100, 0, 100)

    combined = welfare_avg * 0.30 + mort_score * 0.30 + profit_score * 0.40

    if combined >= 90:
        return "A", combined, welfare_avg, mort_avg, profit_avg
    elif combined >= 80:
        return "B", combined, welfare_avg, mort_avg, profit_avg
    elif combined >= 70:
        return "C", combined, welfare_avg, mort_avg, profit_avg
    elif combined >= 60:
        return "D", combined, welfare_avg, mort_avg, profit_avg
    else:
        return "F", combined, welfare_avg, mort_avg, profit_avg


def render_final_summary(week_history):
    """
    Display the end-of-game summary: averages, grade, charts, and Restart button.
    """
    st.subheader("🏁 Final Production Summary")

    grade, score, welfare_avg, mort_avg, profit_avg = compute_grade(week_history)

    grade_colors = {"A": "#2dc653", "B": "#80cc28", "C": "#f5c518",
                    "D": "#f28c28", "F": "#e63946"}
    grade_messages = {
        "A": "Outstanding flock management! Your birds thrived in excellent conditions.",
        "B": "Good job overall. Minor improvements in a few areas would push you to the top.",
        "C": "Average performance. Several management decisions negatively impacted the flock.",
        "D": "Below average. Significant welfare and/or production issues need addressing.",
        "F": "Poor outcome. The flock experienced serious stress, disease risk, and losses.",
    }

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"<div style='text-align:center'>"
            f"<p style='font-size:1em; color:gray; margin-bottom:0'>Overall Grade</p>"
            f"<p style='font-size:4em; font-weight:bold; color:{grade_colors[grade]}; margin:0'>{grade}</p>"
            f"<p style='color:gray'>Score: {score:.1f}/100</p>"
            f"</div>",
            unsafe_allow_html=True
        )
    with col2:
        st.metric("Avg. Welfare Score", f"{welfare_avg:.1f} / 100")
    with col3:
        st.metric("Avg. Mortality Risk", f"{mort_avg:.2f} % / week")
    with col4:
        total_profit = sum(e["outputs"]["profit"] for e in week_history)
        st.metric("Total Est. Profit", f"${total_profit:.0f} / 1,000 birds")

    st.info(grade_messages[grade])

    render_charts(week_history)

    st.divider()
    if st.button("🔄 Restart Game", type="primary"):
        # Clear all session state keys to reset completely
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# ============================================================
# SECTION 8: MAIN APP FUNCTION
# ============================================================

def main():
    init_session_state()
    render_header()

    # ── Game Over State ────────────────────────────────────
    if st.session_state.game_over:
        render_final_summary(st.session_state.week_history)
        return

    week = st.session_state.current_week

    # ── Input Sliders ──────────────────────────────────────
    inputs = render_input_sliders(week)

    st.markdown("")  # spacing

    # ── Submit Button ──────────────────────────────────────
    if st.button(f"✅ Submit Week {week}", type="primary", use_container_width=True):
        outputs = calculate_all_outputs(
            week=week,
            temp=inputs["temp"],
            humidity=inputs["humidity"],
            ventilation=inputs["ventilation"],
            litter_moisture=inputs["litter_moisture"],
            stocking_density=inputs["stocking_density"],
            feed_quality=inputs["feed_quality"],
            lighting=inputs["lighting"],
        )
        feedback = get_all_feedback(
            week=week,
            temp=inputs["temp"],
            humidity=inputs["humidity"],
            ventilation=inputs["ventilation"],
            litter_moisture=inputs["litter_moisture"],
            stocking_density=inputs["stocking_density"],
            feed_quality=inputs["feed_quality"],
            lighting=inputs["lighting"],
            ammonia_risk=outputs["ammonia"],
        )

        # Persist results so they survive slider-triggered reruns
        st.session_state.last_results  = outputs
        st.session_state.last_feedback = feedback

        # Record this week in history
        st.session_state.week_history.append({
            "week":    week,
            "inputs":  dict(inputs),
            "outputs": dict(outputs),
        })

        # Advance to next week (or end game)
        if week >= WEEKS:
            st.session_state.game_over = True
        else:
            st.session_state.current_week = week + 1

        st.rerun()

    # ── Show Last Results (persists across reruns) ─────────
    if st.session_state.last_results and len(st.session_state.week_history) > 0:
        last_week = st.session_state.week_history[-1]["week"]
        st.markdown(f"#### Results from Week {last_week}")
        render_results(st.session_state.last_results, st.session_state.last_feedback)

    # ── Time-Series Charts (appear after Week 2) ───────────
    render_charts(st.session_state.week_history)


if __name__ == "__main__":
    main()
