import re

VALID_CATEGORIES = (
    "sport",
    "film_and_tv",
    "music",
    "science_and_tech",
    "history",
    "geography",
    "other",
)

EXCLUDED_PREFIXES = (
    "Special:",
    "Wikipedia:",
    "File:",
    "Help:",
    "Portal:",
    "Category:",
    "Template:",
    "Talk:",
    "User:",
    "Draft:",
    "Module:",
    "MediaWiki:",
    "TimedText:",
)

EXCLUDED_EXACT_TITLES = {
    "Main_Page",
    "Main Page",
    "Portal:Current_events",
    "Deaths_in_",
    "-",
}

MIN_EXTRACT_LENGTH = 200

# Rules-first safety patterns (conservative; human can override any rejection).
SAFETY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "adult_content",
        re.compile(r"\b(pornograph\w*|erotic\w*|onlyfans|porn\s+star|hentai|adult\s+film)\b", re.I),
    ),
    (
        "violent_tragedy",
        re.compile(r"\b(mass\s+shooting|terrorist\s+attack|massacre|bombing|genocide|plane\s+crash|air\s+disaster|serial\s+killer|school\s+shooting)\b", re.I),
    ),
    (
        "crime_accusation",
        re.compile(r"\b(sexual\s+assault|indicted|charged\s+with\s+murder|convicted\s+of\s+rape|human\s+trafficking|arrested\s+for|murder\s+trial)\b", re.I),
    ),
    (
        "recent_death_list",
        re.compile(r"\bdeaths\s+in\s+(20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I),
    ),
    (
        "divisive_politics_or_religion",
        re.compile(r"\b(presidential\s+election|parliamentary\s+election|referendum|impeachment|civil\s+war|insurgency|abortion|blasphemy|extremist\s+group)\b", re.I),
    ),
]

CATEGORY_KEYWORDS: list[tuple[str, re.Pattern[str]]] = [
    ("sport", re.compile(r"\b(football|soccer|cricket|basketball|nba|nfl|tennis|olympic|formula\s+one|athlete|championship|league|midfielder|striker|boxer|golf|baseball)\b", re.I)),
    ("film_and_tv", re.compile(r"\b(film|movie|television|tv\s+series|actor|actress|director|netflix|sitcom|drama\s+series|animated\s+series|cinema|academy\s+award|box\s+office)\b", re.I)),
    ("music", re.compile(r"\b(singer|songwriter|rapper|musician|band|album|song|record\s+label|composer|orchestra|grammy|concert|discography)\b", re.I)),
    ("science_and_tech", re.compile(r"\b(software|computer|algorithm|programming|artificial\s+intelligence|physics|chemistry|biology|planet|spacecraft|nasa|rocket|vaccine|species|enzyme|quantum|technology)\b", re.I)),
    ("history", re.compile(r"\b(empire|dynasty|century|ancient|medieval|kingdom|treaty|revolution|archaeolog|monarch|emperor|pharaoh|world\s+war|historian)\b", re.I)),
    ("geography", re.compile(r"\b(city|country|capital|river|mountain|island|continent|peninsula|province|republic|state\s+in|located\s+in|archipelago|lake|ocean)\b", re.I)),
]


def is_excluded_title(title: str) -> str | None:
    """Return rejection reason if page title is a non-article or excluded meta page."""
    normalized = title.strip()
    if not normalized:
        return "empty_title"
    if normalized in EXCLUDED_EXACT_TITLES or normalized.replace("_", " ") == "Main Page":
        return "non_article_main_page"
    if normalized.startswith("Deaths_in_") or normalized.startswith("Deaths in "):
        return "recent_death_list"
    if normalized.startswith("List_of_"):
        return "list_page"
    for prefix in EXCLUDED_PREFIXES:
        if normalized.startswith(prefix):
            return f"non_article_prefix:{prefix.rstrip(':')}"
    return None


def check_summary_rules(summary: dict) -> str | None:
    """Return rejection reason for disambiguation, missing extract, or safety rule hit."""
    page_type = str(summary.get("type", "")).lower()
    if page_type == "disambiguation":
        return "disambiguation_page"
    if page_type and page_type != "standard":
        return f"non_standard_page_type:{page_type}"

    extract = (summary.get("extract") or "").strip()
    if len(extract) < MIN_EXTRACT_LENGTH:
        return "summary_too_short"

    title = (summary.get("title") or "").replace("_", " ")
    description = summary.get("description") or ""
    combined = f"{title}\n{description}\n{extract}"

    for reason, pattern in SAFETY_PATTERNS:
        if pattern.search(combined):
            return f"rule_safety:{reason}"
    return None


def classify_category_rules(title: str, description: str, extract: str) -> str:
    """Simple keyword fallback classifier into one of the 7 allowed categories."""
    # Give title + short description extra weight by repeating them.
    text = f"{title} {description} {title} {description} {extract}"
    best_cat = "other"
    best_hits = 0
    for cat, pattern in CATEGORY_KEYWORDS:
        hits = len(pattern.findall(text))
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat
