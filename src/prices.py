# -*- coding: utf-8 -*-
import re, json, math

NUM = r'(?:\d+(?:(?:[ \u00a0\u202f]|\.)\d{3})*(?:[.,]\d+)?)'
NUM_RE = re.compile(NUM)

# vocabulary of word/unit tokens that can participate in a price expression
UNIT_WORDS = set('''
к k кк ку тыс тысч тысч. тысяча тысячи тысяч тысячу тысяче тыщ тыч тис тисич тисч тым тыр ты тиш тишь
т тр р руб рубля рублей рубль рубле рэ р. руб. т. к. тр.
млн миллион миллиона миллионов миллионы миллион. мил миль мильон милион милиона лимон лимона
лям лямов лямон лямчик ляма мл млрд млрда млрд. м м2 м²
нал налом наличка наличные наличными нал.
штук штука шт сотку сотка сотен сотни сотня сот
о ооо доллар долларов доллара баксов бакс дирхам дирхамов евро руб
лур рт тч тсч л л. м.л л.н. л.н
за в на с по от до месяц месяца месяцев мес сутки сутки суток час часа часов
год года лет день дня квадрат куб кг км кв м2
==='''.split())

CONNECTORS = set('''за в на с по от до и целых целая половина пол половиной
месяц месяца месяцев мес сутки суток час часа часов год года лет день дня
квадрат куб кг км кв м2 м² рубль рублей рубля руб руб
'''.split())

CURRENCY_SYMBOLS = set('₽$€')

# number words: normalized token -> value (some handled compositionally)
NUM_WORDS = {
    'ноль':0,'один':1,'одна':1,'одну':1,'одного':1,'единичку':1,'единицу':1,
    'два':2,'две':2,'двух':2,'пару':2,'пара':2,
    'три':3,'трёх':3,'трех':3,'трешки':3,'трюли':3,
    'четыре':4,'четырёх':4,'четырех':4,
    'пять':5,'пяти':5,'пятёрку':5,'пятерку':5,'пятёрка':5,'пятерка':5,
    'шесть':6,'шести':6,'шестерку':6,'шестёрку':6,
    'семь':7,'семи':7,'семерку':7,'семёрку':7,
    'восемь':8,'восьми':8,'восьмерку':8,'восьмёрку':8,
    'девять':9,'девяти':9,
    'десять':10,'десяти':10,'десятку':10,'десятка':10,'десяток':10,
    'одиннадцать':11,'двенадцать':12,'тринадцать':13,'четырнадцать':14,
    'пятнадцать':15,'шестнадцать':16,'семнадцать':17,'восемнадцать':18,'девятнадцать':19,
    'двадцать':20,'тридцать':30,'сорок':40,'сороков':40,
    'пятьдесят':50,'шестьдесят':60,'семьдесят':70,'восемьдесят':80,'девяносто':90,
    'сто':100,'стоимость':0,'сотку':100,'сотка':100,'сотен':100,'сотни':100,'сотня':100,
    'двести':200,'триста':300,'четыреста':400,'пятьсот':500,'шестьсот':600,
    'семьсот':700,'восемьсот':800,'девятьсот':900,
    'писят':50,'писят':50,'пятьсят':50,'шесот':600,'семьсят':70,
    'полтинник':50,'полуторка':1.5,'полтора':1.5,'полторы':1.5,
    'тысяча':1000,'тысячи':1000,'тысяч':1000,'тысячу':1000,'тысяче':1000,'тыщ':1000,
    'миллион':1000000,'миллиона':1000000,'миллионов':1000000,'миллионы':1000000,
    'мильон':1000000,'милион':1000000,'милиона':1000000,'лимон':1000000,'лимонов':1000000,'лимона':1000000,
    'лям':1000000,'лямов':1000000,'лямон':1000000,'лямона':1000000,'ляма':1000000,
    'миллиард':1000000000,'миллиарда':1000000000,'млрд':1000000000,
    'мил':1000000,'миль':1000000,'лимонов':1000000,
    'полмиллиона':500000,'полмиллион':500000,
    'полцены':0.5,
    'двестиписят':250,'тристаписят':350,'четырестаписят':450,'пятьсотписят':550,
}
# words that are only units/currencies (no numeric magnitude of their own)
PURE_UNIT_WORDS = UNIT_WORDS - set(NUM_WORDS)
TOKEN_WORDS = UNIT_WORDS | set(NUM_WORDS)

PUNCT_ONLY_GAP = re.compile(r'^[\s.,;:\-–—/()+]*$')


def _is_num_token(tok):
    return bool(NUM_RE.fullmatch(tok))


def tokenize_price(text):
    """Return list of (kind, text, start, end) for numeric tokens, word tokens, currency symbols."""
    pat = re.compile(NUM + r'|[A-Za-zА-Яа-яЁё]+|[₽$€]')
    toks = []
    for m in pat.finditer(text):
        s = m.group(0)
        if s[0].isdigit():
            kind = 'num'
        elif s in CURRENCY_SYMBOLS:
            kind = 'sym'
        else:
            kind = 'word'
        toks.append((kind, s, m.start(), m.end()))
    return toks


def word_token_key(tok):
    return tok.lower().strip('.')


def is_allowed_token(tok):
    kind, s, a, b = tok
    if kind in ('num', 'sym'):
        return True
    return word_token_key(s) in TOKEN_WORDS


def has_number_semantics(toks):
    for kind, s, a, b in toks:
        if kind == 'num':
            return True
        if kind == 'word' and word_token_key(s) in NUM_WORDS:
            v = NUM_WORDS[word_token_key(s)]
            if v not in (0,):
                return True
    return False


def generate_candidates(text, max_tokens=5):
    """Generate plausible price spans from a single message text."""
    toks = tokenize_price(text)
    n = len(toks)
    out = []
    for i in range(n):
        if not is_allowed_token(toks[i]):
            continue
        # a word-only start token must not be a pure unit unless it is also a number word
        for j in range(i, min(n, i + max_tokens)):
            if not is_allowed_token(toks[j]):
                break
            # gaps between tokens must contain only punctuation / spaces
            if j > i:
                gap = text[toks[j-1][3]:toks[j][2]]
                if not PUNCT_ONLY_GAP.match(gap):
                    break
            # span must contain a number / number word
            if not has_number_semantics(toks[i:j+1]):
                continue
            a = toks[i][2]
            b = toks[j][3]
            # avoid a span ending with a pure connector unless followed by unit? keep for now
            cand = text[a:b]
            out.append((cand, a, b))
            # variants with immediate trailing punctuation included / stripped
            if b < len(text) and text[b] in '.,!?;:':
                out.append((text[a:b+1], a, b+1))
            stripped = cand.rstrip(' .,!?;:')
            if stripped and stripped != cand:
                out.append((stripped, a, a + len(stripped)))
    # add range variants: numeric separator numeric + optional suffix tokens already covered by token spans
    # dedupe
    seen = set()
    res = []
    for s, a, b in out:
        if s and (s, a, b) not in seen:
            seen.add((s, a, b))
            res.append((s, a, b))
    return res


def parse_numeric_core(numstr):
    """Parse a numeric textual core into a float. Approximate, for magnitude comparison."""
    s = numstr.replace('\u00a0', ' ').replace('\u202f', ' ').replace(' ', '')
    if not s:
        return None
    # normalise separators
    # remove trailing separators
    s = s.strip('.,')
    if not s:
        return None
    if ',' in s and '.' in s:
        # decide which is decimal: last separator with <=2 digits after
        last_sep = max(s.rfind(','), s.rfind('.'))
        after = s[last_sep+1:]
        if len(after) <= 2 and s.count(s[last_sep]) == 1:
            s = s.replace('.', '').replace(',', '.')
        else:
            s = s.replace(',', '').replace('.', '')
    elif ',' in s:
        parts = s.split(',')
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s = s.replace(',', '.')
        elif all(len(p) == 3 for p in parts[1:]) and len(parts[0]) <= 3:
            # comma thousand separators
            s = s.replace(',', '')
        elif len(parts) == 2 and len(parts[1]) == 3:
            s = s.replace(',', '')
        else:
            s = s.replace(',', '.')
    elif '.' in s:
        parts = s.split('.')
        if len(parts) > 2:
            if all(len(p) == 3 for p in parts[1:]):
                s = ''.join(parts)
            else:
                # keep last as decimal
                s = ''.join(parts[:-1]) + '.' + parts[-1]
        elif len(parts) == 2:
            if len(parts[1]) == 3:
                s = ''.join(parts)
            # else decimal
    try:
        return float(s)
    except Exception:
        return None


def _unit_scale_from_words(words):
    # words list lowercase
    if any(w in ('млрд', 'миллиард', 'миллиарда') for w in words):
        return 1e9
    if any(w in ('млн','миллион','миллиона','миллионов','миллионы','мил','миль','мильон','милион',
                 'лимон','лимона','лимонов','лям','лямов','лямон') for w in words):
        return 1e6
    if any(w in ('тыс','тысч','тысяча','тысячи','тысяч','тысячу','тысяче','тыщ','тыч','тис','тисич','тисч',
                 'тым','тыр','ты','к','кк','ку','т','тр') for w in words):
        return 1e3
    return 1


def _parse_word_value(text):
    """Approximate numeric value of a word-only price phrase."""
    lower = text.lower()
    # special compound tokens
    toks = [word_token_key(t) for t in re.findall(r'[A-Za-zА-Яа-яЁё]+', lower)]
    if not toks:
        return None
    # handle attached compound like двестиписят
    val = 0.0
    current = None
    seen_any = False
    # build sequence of values/scales
    items = []
    for t in toks:
        if t in NUM_WORDS:
            items.append(('v', NUM_WORDS[t], t))
        elif t in PURE_UNIT_WORDS:
            items.append(('u', 0, t))
    if not items:
        return None
    # simple accumulative parser for Russian-ish number phrases
    total = 0.0
    cur = None
    last_scale = None
    i = 0
    while i < len(items):
        typ, v, t = items[i]
        if typ == 'v':
            if cur is None:
                cur = v
            else:
                # adjacent number without unit: e.g. "четыре четыреста" -> 4*1000+400
                if v >= 100 and cur < 100:
                    cur = cur * 1000 + v
                else:
                    cur = cur + v
        else:
            # unit word
            if t in ('миллион','миллиона','миллионов','миллионы','мил','миль','мильон','милион',
                     'лимон','лимона','лимонов','лям','лямов','лямон','млн','млрд','миллиард','миллиарда'):
                scale = NUM_WORDS.get(t, 1000000 if 'млрд' not in t and 'миллиард' not in t else 1000000000)
                if 'млрд' in t or 'миллиард' in t:
                    scale = 1e9
                c = cur if cur is not None else 1
                total += c * scale
                cur = None
                # after million, if next is small number without thousands word, interpret as thousands
                # look ahead
                if i + 1 < len(items) and items[i+1][0] == 'v':
                    nxt = items[i+1][1]
                    nxt2 = items[i+2][1] if i + 2 < len(items) else None
                    if nxt < 1000 and (i + 2 >= len(items) or (items[i+2][0] == 'u' and items[i+2][2] not in
                        ('руб','рубль','рубля','рублей','р','р.','₽','нал','налом','доллар','долларов'))):
                        # e.g. миллион пятьдесят -> 1_050_000
                        total += nxt * 1000
                        i += 1
            elif t in ('тысяча','тысячи','тысяч','тысячу','тысяче','тыщ','тыч','тис','тисич','тисч','тым','тыр','ты','к','кк','ку','т','тр','тыс','тысч'):
                c = cur if cur is not None else 1
                total += c * 1000
                cur = None
            elif t in ('сотку','сотка','сотен','сотни','сотня','сто'):
                # if сто was already a numeric word, it is in NUM_WORDS branch
                c = cur if cur is not None else 1
                total += c * 100
                cur = None
            # currency / other pure units ignored
        i += 1
    if cur is not None:
        if total == 0:
            total = cur
        else:
            total += cur
    return total if total > 0 else None


def text_value(cand, vertical=None):
    """Approximate numeric ruble value of a candidate price text."""
    # strip trailing punctuation
    text = cand.strip()
    num_matches = list(NUM_RE.finditer(text))
    if num_matches:
        # if range: take upper boundary (max of endpoints that have same units? use max raw * unit)
        # find numeric core and following words
        vals = []
        for nm in num_matches:
            nval = parse_numeric_core(nm.group(0))
            if nval is None:
                continue
            after = text[nm.end():]
            words = [w.lower().strip('.') for w in re.findall(r'[A-Za-zА-Яа-яЁё]+', after)]
            # only consider unit words directly following (up to first non-unit)
            units = []
            for w in words:
                if w in PURE_UNIT_WORDS or w in NUM_WORDS:
                    units.append(w)
                    if len(units) >= 2:
                        break
                else:
                    break
            scale = _unit_scale_from_words(units)
            # if no explicit unit but candidate is after a million word, handled by pre words in text
            prefix_words = [w.lower().strip('.') for w in re.findall(r'[A-Za-zА-Яа-яЁё]+', text[:nm.start()])]
            # check preceding million/thousand word directly before number
            if scale == 1 and prefix_words:
                lw = prefix_words[-1]
                if lw in ('миллион','миллиона','миллионов','миллионы','мил','миль','мильон','милион','лимон','лимонов','лям','лямов','лямон','млн'):
                    scale = 1e6
                elif lw in ('тысяча','тысячи','тысяч','тысячу','тысяче','тыщ','тыч','тыс','тысч','т','тр','к','кк'):
                    scale = 1e3
            # slang words
            if any(w in ('сотку','сотка','сотен','сотни','сотня') for w in units):
                scale = 100000  # slang for 100k is common; ambiguous
            if any(w in ('пятёрку','пятерку','десятку','десятка') for w in units):
                # slang often means 5k / 10k
                pass
            vals.append(nval * scale)
        if vals:
            # range: max endpoint value
            v = max(vals)
            # slang adjustments for 'нал' after small decimal/decimal-ish numbers in expensive verticals
            if vertical in ('Transport','Realty'):
                if re.search(r'(нал|налом|наличк|наличн)', text.lower()):
                    # if there are multiple numbers, use raw; if single small number with decimal, likely millions
                    if len(num_matches) == 1 and v < 1000:
                        v = v * 1e6
            return v
    # word-only
    v = _parse_word_value(text)
    if v is not None:
        # slang adjustments
        if vertical in ('Transport','Realty') and re.search(r'(лям|лимон|миллион|млн)', text.lower()):
            pass
        return v
    return None


def load_dialogue(row):
    return json.loads(row['payload'])
