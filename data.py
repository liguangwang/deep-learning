"""Invented RF catalog and queries. No real engineering specifications."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    text: str
    topic: int
    band: int
    stage: int


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    gold: str
    group: str = "standard"


# Descriptions, encoder training phrases, and independent query phrasing.
TOPICS = (
    ("feed match impedance network trim reflection",
     "impedance match,adjust feed,matching network,tune return loss,reflection matching",
     ("feed match adjustment", "reflection after feed trim", "adjust the impedance network",
      "tuning input match", "return loss at input", "bring the port to target impedance")),
    ("ground clearance keepout edge copper antenna spacing",
     "ground keepout,copper clearance,edge spacing,radiator setback,metal free area",
     ("ground edge clearance", "copper keepout spacing", "setback of conductive fill",
      "reserve area around the radiator", "metal clearance next to radiator", "distance from board edge copper")),
    ("substrate dielectric stackup laminate thickness material",
     "board material,dielectric thickness,stackup selection,laminate substrate,permittivity layer",
     ("laminate thickness choice", "stackup material dielectric", "select board substrate",
      "board layer permittivity", "material selection for insulating layer", "substrate thickness selection")),
    ("connector launch reference plane calibration fixture deembed",
     "reference plane,remove fixture,calibrate connector,deembed launch,measurement reference",
     ("deembed connector launch", "fixture calibration plane", "remove the test adaptor response",
      "shift measurement reference", "subtract connector fixture", "calibrate port before testing")),
    ("radiation gain chamber pattern orientation direction",
     "radiation pattern,chamber gain,azimuth direction,antenna orientation,far field polarization",
     ("measure chamber gain", "check radiation pattern", "measure azimuth direction",
      "compare far field orientation", "polarization pattern test", "gain versus direction")),
    ("coupling isolation pair adjacent ports spacing crosstalk",
     "pair isolation,adjacent antenna,port coupling,crosstalk,antenna separation",
     ("isolation between ports", "coupling adjacent pair", "separate the two antennas",
      "crosstalk across ports", "adjacent port interaction", "decouple antenna elements")),
    ("sweep resonance bandwidth passband frequency span markers",
     "measure bandwidth,resonance sweep,frequency markers,passband span,sweep interval",
     ("sweep frequency bandwidth", "resonance marker spacing", "estimate operating bandwidth",
      "capture the passband span", "find frequency endpoints", "choose sweep interval")),
    ("housing detune enclosure cover assembly plastic mount",
     "case detuning,plastic housing,cover assembly,enclosure effect,mechanical mount",
     ("housing detune after assembly", "impact of plastic cover", "mount inside the enclosure",
      "retune after fitting case", "assembled cover perturbation", "plastic shell shifts resonance")),
)
BANDS = (
    ("low", "lf", "subghz", "bandl"),
    ("mid", "mf", "microwave", "bandm"),
    ("high", "hf", "mmwave", "bandh"),
)
STAGES = (
    ("prototype", "proto", "early", "phasea"),
    ("qualification", "qual", "validation", "phaseb"),
    ("production", "prod", "release", "phasec"),
)
CLASH = ("reflection", "edge", "thickness", "connector", "chamber", "ports", "frequency", "assembly")


def rule_id(topic, band, stage):
    return f"r{topic}-{band}-{stage}"


def dataset():
    corpus, feedback, test, stress = [], [], [], []
    for topic, (description, _, phrases) in enumerate(TOPICS):
        for band, names in enumerate(BANDS):
            for stage, stages in enumerate(STAGES):
                key = rule_id(topic, band, stage)
                # A small distractor in the catalog prevents perfect separation
                # by single words. All rows remain invented, with no dimensions.
                neighbor = CLASH[(topic + stage + band + 1) % len(CLASH)]
                corpus.append(Rule(key, f"{description} {names[0]} {stages[0]} note {neighbor}",
                                   topic, band, stage))
                split = (topic + band + stage) % 3
                if split == 0:
                    for v in range(2):
                        s = f"{phrases[v]} {names[v]} {stages[v]} rule"
                        feedback.append(Query(f"F-{key}-{v}", s, key))
                elif split == 1:
                    for v in range(2):
                        s = f"which guidance covers {phrases[2+v]} {names[v+1]} {stages[2-v]}"
                        test.append(Query(f"T-{key}-{v}", s, key))
                else:
                    # Unregistered aliases encode information unavailable to
                    # the filter. The gold conditions still vary across rows.
                    stress.append(Query(f"S-{key}-known",
                                        f"{phrases[4]} {names[2]} {stages[2]} background {neighbor}",
                                        key, "distractor"))
                    stress.append(Query(f"S-{key}-blind",
                                        f"{phrases[5]} {names[3]} {stages[3]} background {neighbor}",
                                        key, "unknown_alias"))
    return corpus, feedback, test, stress


def training_rows():
    for idx, (description, training, _) in enumerate(TOPICS):
        for text in [description, *training.split(",")]:
            yield text, idx
