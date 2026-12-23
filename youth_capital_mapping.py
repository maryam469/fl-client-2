# ============================================================
# YOUTH / ADOLESCENT MAPPING OF THE 16 CAPITAL CATEGORIES
#
# Reviewer point 1: the capital categories should be shown to fit youth and
# adolescent psychology. Each capital is mapped to:
#   - a youth-friendly label (only the two workplace-oriented categories are renamed),
#   - the Positive Youth Development "5Cs" (Lerner et al., 2005, Journal of Early
#     Adolescence 25(1)): Competence, Confidence, Connection, Character, Caring,
#   - the theory it comes from, and the youth evidence behind it.
#
# The model itself is not changed: the 16 predicted labels stay the same.
# Youth mode only changes how a result is displayed and interpreted.
# ============================================================

YOUTH_CAPITAL_MAP = {
    "Creative Capital": {
        "youth_label": "Creative Capital",
        "pyd_5c": ["Competence"],
        "basis": "Creativity in arts, play and problem-solving; a core developmental asset "
                 "(Search Institute, 'creative activities').",
    },
    "Cultural Capital": {
        "youth_label": "Cultural Capital",
        "pyd_5c": ["Competence", "Connection"],
        "basis": "Bourdieu (1986) developed it to explain children's school achievement; "
                 "Lareau (2003) 'Unequal Childhoods'.",
    },
    "Digital Capital": {
        "youth_label": "Digital Capital",
        "pyd_5c": ["Competence"],
        "basis": "Ragnedda (2018); digital skills and access of young people.",
    },
    "Economic Capital": {
        "youth_label": "Economic Capital (family resources)",
        "pyd_5c": ["Connection"],
        "basis": "For minors this reflects family and household resources.",
    },
    "Emotional Capital": {
        "youth_label": "Emotional Capital",
        "pyd_5c": ["Confidence", "Caring"],
        "basis": "Reay (2004): emotional investment in children's education; emotion "
                 "regulation is central to adolescent development.",
    },
    "Experiential Capital": {
        "youth_label": "Experiential Capital",
        "pyd_5c": ["Competence"],
        "basis": "Learning from life experience, trips, sport and activities.",
    },
    "Human Leadership Capital": {
        "youth_label": "Peer Leadership Capital",
        "pyd_5c": ["Character", "Confidence"],
        "basis": "Workplace term renamed for youth: leadership in class, teams and clubs "
                 "(Search Institute, 'youth as resources').",
    },
    "Intellectual Capital": {
        "youth_label": "Intellectual / Academic Capital",
        "pyd_5c": ["Competence"],
        "basis": "Academic and cognitive competence (PYD 'Competence').",
    },
    "Organizational Capital": {
        "youth_label": "School / Institutional Capital",
        "pyd_5c": ["Connection"],
        "basis": "Workplace term renamed for youth: belonging to school, clubs and "
                 "institutions (Search Institute, 'school engagement').",
    },
    "Physical Capital": {
        "youth_label": "Physical Capital",
        "pyd_5c": ["Competence"],
        "basis": "Health, sport and the body; Shilling (1993) bodily capital.",
    },
    "Psychological Capital": {
        "youth_label": "Psychological Capital",
        "pyd_5c": ["Confidence"],
        "basis": "Luthans et al. (2007) hope, efficacy, resilience, optimism; since "
                 "validated with student populations.",
    },
    "Religious Capital": {
        "youth_label": "Religious Capital",
        "pyd_5c": ["Character", "Connection"],
        "basis": "Religious community and practice (Verter, 2003).",
    },
    "Reputational Capital": {
        "youth_label": "Reputational / Peer-Status Capital",
        "pyd_5c": ["Confidence", "Connection"],
        "basis": "Peer status and online reputation, which matter strongly in adolescence.",
    },
    "Social Capital": {
        "youth_label": "Social Capital",
        "pyd_5c": ["Connection", "Caring"],
        "basis": "Coleman (1988), American Journal of Sociology 94: developed using "
                 "high-school students' data.",
    },
    "Spiritual Capital": {
        "youth_label": "Spiritual Capital",
        "pyd_5c": ["Character"],
        "basis": "Meaning, purpose and values (Search Institute, 'positive identity').",
    },
    "Temporal Capital": {
        "youth_label": "Temporal Capital (time use)",
        "pyd_5c": ["Competence"],
        "basis": "How time is used: study, rest, screen time (Search Institute, "
                 "'constructive use of time').",
    },
}


def youth_label(capital):
    """Youth-friendly name of a predicted capital (unknown names are returned as they are)."""
    return YOUTH_CAPITAL_MAP.get(str(capital), {}).get("youth_label", str(capital))


def pyd_5c(capital):
    return YOUTH_CAPITAL_MAP.get(str(capital), {}).get("pyd_5c", [])


if __name__ == "__main__":
    for cap, info in YOUTH_CAPITAL_MAP.items():
        print(f"{cap:26s} -> {info['youth_label']:38s} 5Cs: {', '.join(info['pyd_5c'])}")
