# -*- coding: utf-8 -*-
import re, json, math
import numpy as np
import prices

# ------------------------- keyword stems -------------------------
STEM_GROUPS = {
    'offer': ['готов','предлаг','купл','забер','возьм','рассматрив','рассмотрю','уступ','плач','предлож',
              'хочу','хотел','берем','берем','выкуп','закаж','оформ'],
    'budget': ['бюджет','рассчитыв','рассчит','располаг','потолок','лимит','максим','крайн','окончательн',
               'в районе','примерно','около','пределах','не более','не дороже','дешевле','дороже'],
    'seller_accept': ['отдад','продад','отдашь','продашь','уступи','договор','согласен','согласн','устроит',
                      'подходит','рассмотр','интересно','забирай','берет','может','можем','могу','давай'],
    'reference': ['продал','купил','покупал','стоит','стоят','стоило','нашел','нашли','видел','видела',
                  'объявлен','рынок','сайт','авито','магазин','новый','новая','зарплат','кредит','ипотек',
                  'долг','налог','доставк','комисси','залог','штраф','ремонт','вложен','процент',
                  'предлагали','предлагают','предлагает','стоимость','цена','цену','цене','ценник','прайс'],
    'discount': ['скид','сниз','скин','торг'],
    'cash': ['налич','нал'],
    'question': ['?'],
    'neg': ['не готов','не буду','не хочу','не возьм','не купл','не отдам','не продам','не устраивает',
            'не интересно','неинтересно','не рассматрива','не потяну','не могу','нет денег','денег нет',
            'не подходит','не согласен','не согласна','не нравится','не устроит'],
    'too_expensive': ['дорого','дороговато','дороже','смешно','несерьезно','не серьезно','завышен','перебор','много'],
    'max_words': ['максимум','максимально','крайн','окончательн','не более','не дороже','потолок','лимит'],
    'ready_words': ['готов','готова','готовы','предлагаю','предлагаем','предложу','куплю','заберу','возьму',
                    'рассчитываю','рассматриваю','рассмотрите','рассмотри','плачу','дам','заплачу','выкуплю'],
    'ask_price': ['сколько','цена','цену','цене','ценник','стоимост','стоит','стоить','бюджет','крайн',
                  'окончательн','за сколько','какую сумму','какая сумма','рассчитыв','рассчит','торг',
                  'уступ','скидк','дешевле','дорого','ваши условия','ориентир','предлагаете','планируете',
                  'готовы','сколько будет','цена вопроса','какая цена','почем','почём','во сколько',
                  'на какую сумму','какой бюджет','финансов','ценовой','ценовая'],
    'seller_reply': ['отдам','отдаю','продам','продаю','согласен','согласна','уступаю','уступлю','забирайте',
                     'приезжайте','договоримся','подходит','устроит','устраивает','рассмотрю','подумаю'],
}

PRE_EXACT = ['за','до','по','от','на','с','в','не','более','максимум','бюджет','примерно','около',
             'районе','пределах','только','всего','сумма','сумму','цену','цена','ценник','плачу','дам',
             'предлагаю','предлагаем','готова','готов','готовы','куплю','заберу','возьму','могу','хочу',
             'хотел','есть','крайняя','окончательная','рублей','тысяч','тыс','к','т','р','тр','млн','нал']
NEXT_EXACT = ['отдадите','отдашь','продадите','продашь','заберу','куплю','возьму','готов','готова','готовы',
              'договоримся','уступите','уступишь','рассмотрите','рассматриваете','интересно','устроит',
              'устраивает','можете','может','дадите','отдаете','продаете','будете','рублей','руб','тыс','к','р','тр','млн','?','?',
              'сегодня','завтра','сейчас','сразу']

VERTICALS = ['Goods','Transport','Realty','Services']
QTY_WORDS = set('''шт штук штуки штука человек чел часа часов час минут минуты минута мин
лет года год месяцев месяца месяц мес дней день дня суток сутки недель недели неделя
см мм метр метров метра кв квадрат квадратных этаж этажа этажей процентов процент
кг килограмм килограмма км литр литров литра раз раза размер размера страниц листов
руб рублей рубля р р. руб. тыс тысяч тысяча т к к. ₽ $ €'''.split())


def stems_for(text, stems):
    low = text.lower()
    return 1 if any(s in low for s in stems) else 0


def word_list(text):
    return re.findall(r'[A-Za-zА-Яа-яЁё0-9]+', text.lower())


def cand_has_letters(text):
    return bool(re.search(r'[A-Za-zА-Яа-яЁё]', text))


def build_dialogue(chat_id, vertical, target, msgs):
    """Build feature rows for one dialogue. Returns list of dict rows (without dense vector)."""
    # collect candidates for every message
    cands = []
    for mi, m in enumerate(msgs):
        text = m.get('text','') or ''
        side = 1 if m.get('side') else 0
        for (s,a,b) in prices.generate_candidates(text):
            val = prices.text_value(s, vertical)
            cands.append({'text': s, 'start': a, 'end': b, 'msg_idx': mi, 'side': side,
                          'text_full': text, 'value': val})
    n_cands = len(cands)
    # per-side value stats
    all_vals = [c['value'] for c in cands if c['value'] is not None and c['value'] > 0]
    buyer_vals = [c['value'] for c in cands if c['value'] is not None and c['value'] > 0 and c['side']==0]
    seller_vals = [c['value'] for c in cands if c['value'] is not None and c['value'] > 0 and c['side']==1]
    max_all = max(all_vals) if all_vals else 0
    max_buyer = max(buyer_vals) if buyer_vals else 0
    max_seller = max(seller_vals) if seller_vals else 0
    med_buyer = float(np.median(buyer_vals)) if buyer_vals else 0
    med_all = float(np.median(all_vals)) if all_vals else 0
    min_buyer = min(buyer_vals) if buyer_vals else 0
    # message stats
    n_msgs = len(msgs)
    n_buyer_msgs = sum(1 for m in msgs if not m.get('side'))
    n_seller_msgs = n_msgs - n_buyer_msgs
    buyer_text = '\n'.join((m.get('text','') or '') for m in msgs if not m.get('side'))
    seller_text = '\n'.join((m.get('text','') or '') for m in msgs if m.get('side'))
    # count candidates per message
    per_msg_count = {}
    for c in cands:
        per_msg_count[c['msg_idx']] = per_msg_count.get(c['msg_idx'], 0) + 1
    # value ranks
    # number of candidates with strictly greater value (all/buyer)
    # text counts
    text_count = {}
    for c in cands:
        text_count[c['text']] = text_count.get(c['text'], 0) + 1
    # value count per rounding
    value_count = {}
    value_count_buyer = {}
    value_count_seller = {}
    for c in cands:
        if c['value'] is not None:
            key = round(c['value'], 6)
            value_count[key] = value_count.get(key, 0) + 1
            if c['side'] == 0:
                value_count_buyer[key] = value_count_buyer.get(key, 0) + 1
            else:
                value_count_seller[key] = value_count_seller.get(key, 0) + 1
    text_count_buyer = {}
    text_count_seller = {}
    for c in cands:
        if c['side'] == 0:
            text_count_buyer[c['text']] = text_count_buyer.get(c['text'], 0) + 1
        else:
            text_count_seller[c['text']] = text_count_seller.get(c['text'], 0) + 1
    buyer_indices = [i for i, c in enumerate(cands) if c['side'] == 0]
    seller_indices = [i for i, c in enumerate(cands) if c['side'] == 1]
    all_indices = list(range(len(cands)))
    first_text_idx = {}
    last_text_idx = {}
    for i, c in enumerate(cands):
        first_text_idx.setdefault(c['text'], i)
        last_text_idx[c['text']] = i
    first_val_idx = {}
    last_val_idx = {}
    for i, c in enumerate(cands):
        if c['value'] is not None:
            key = round(c['value'], 6)
            first_val_idx.setdefault(key, i)
            last_val_idx[key] = i
    # candidates/values per message (for cross-message context)
    msg_vals = {}
    msg_texts_lower = []
    msg_sides = []
    for mi2, mm in enumerate(msgs):
        mt = (mm.get('text','') or '')
        msg_texts_lower.append(mt.lower())
        msg_sides.append(1 if mm.get('side') else 0)
    for c in cands:
        if c['value'] is not None and c['value'] > 0:
            msg_vals.setdefault(c['msg_idx'], []).append(c['value'])
    msg_maxval = {k: max(v) for k, v in msg_vals.items() if v}
    # whether a message has alphanumeric text outside its candidate spans
    msg_other_alnum = {}
    for mi2 in range(n_msgs):
        spans = [(c['start'], c['end']) for c in cands if c['msg_idx'] == mi2]
        t2 = msgs[mi2].get('text','') or ''
        other_chars = []
        for idx2, ch2 in enumerate(t2):
            if not any(a2 <= idx2 < b2 for a2, b2 in spans):
                other_chars.append(ch2)
        msg_other_alnum[mi2] = int(any(ch2.isalnum() for ch2 in other_chars))
    # last seller message strictly before each message, and any prior seller price question
    last_seller_before = []
    seller_ask_ever_before = []
    last_seller = -1
    asked_price = 0
    for mi2 in range(n_msgs):
        last_seller_before.append(last_seller)
        seller_ask_ever_before.append(asked_price)
        if msg_sides[mi2] == 1:
            last_seller = mi2
            if stems_for(msg_texts_lower[mi2], STEM_GROUPS['ask_price']):
                asked_price = 1
    # occurrence index within message
    msg_cand_seen = {}
    rows = []
    for ci, c in enumerate(cands):
        text = c['text_full']
        a, b = c['start'], c['end']
        side = c['side']
        mi = c['msg_idx']
        msg = msgs[mi]
        mtext = c['text_full']
        mlen = max(1, len(mtext))
        val = c['value']
        prev = mtext[max(0,a-90):a]
        nxt = mtext[b:b+90]
        prev2 = mtext[max(0,a-30):a]
        nxt2 = mtext[b:b+30]
        prev_words = word_list(prev)
        nxt_words = word_list(nxt)
        m_words = word_list(mtext)
        lower_c = c['text'].lower()
        # number of candidates with greater value
        if val is not None:
            greater_all = sum(1 for x in all_vals if x > val + 1e-9)
            greater_buyer = sum(1 for x in buyer_vals if x > val + 1e-9)
            greater_seller = sum(1 for x in seller_vals if x > val + 1e-9)
            ratio_all = val / max_all if max_all > 0 else 0
            ratio_buyer = val / max_buyer if max_buyer > 0 else 0
            ratio_seller = val / max_seller if max_seller > 0 else 0
            ratio_med = val / med_all if med_all > 0 else 0
            is_max_all = int(val >= max_all - 1e-9 and max_all > 0)
            is_max_buyer = int(val >= max_buyer - 1e-9 and max_buyer > 0)
            is_max_seller = int(val >= max_seller - 1e-9 and max_seller > 0)
            same_val_count = value_count.get(round(val,6), 1)
        else:
            greater_all = greater_buyer = greater_seller = n_cands
            ratio_all = ratio_buyer = ratio_seller = ratio_med = 0
            is_max_all = is_max_buyer = is_max_seller = 0
            same_val_count = 0
        # digit/format features
        num_digits = sum(ch.isdigit() for ch in c['text'])
        # find numeric core end to detect attached unit
        nm = prices.NUM_RE.search(c['text'])
        attached = 0
        space_between = 0
        if nm:
            if nm.end() < len(c['text']):
                if c['text'][nm.end()].isalpha():
                    attached = 1
                elif c['text'][nm.end()].isspace():
                    space_between = 1
        numstr = nm.group(0) if nm else ''
        has_space_th = 1 if re.search(r'\d[ \u00a0\u202f]\d{3}', numstr) else 0
        has_dot_th = 1 if re.search(r'\d\.\d{3}', numstr) else 0
        has_comma_dec = 1 if re.search(r'\d,\d', numstr) else 0
        # position of candidate in message candidates
        idx_in_msg = 0
        for c2 in cands[:ci]:
            if c2['msg_idx'] == mi:
                idx_in_msg += 1
        # message-level keyword flags
        mlow = mtext.lower()
        # previous / next exact tokens
        prev_last3 = prev_words[-3:]
        nxt_first3 = nxt_words[:3]
        row = {}
        row['chat_id'] = chat_id
        row['vertical'] = vertical
        row['target'] = target
        row['cand_text'] = c['text']
        row['label'] = 1 if (target != 'NONE' and c['text'] == target) else 0
        # basic numeric
        row['has_val'] = int(val is not None)
        row['value'] = (val if val is not None else -1.0)
        row['logv'] = (math.log1p(max(val,0)) if val is not None and val > 0 else -1.0)
        row['ratio_all'] = ratio_all
        row['ratio_buyer'] = ratio_buyer
        row['ratio_seller'] = ratio_seller
        row['ratio_med'] = ratio_med
        row['greater_all'] = greater_all
        row['greater_buyer'] = greater_buyer
        row['greater_seller'] = greater_seller
        row['is_max_all'] = is_max_all
        row['is_max_buyer'] = is_max_buyer
        row['is_max_seller'] = is_max_seller
        row['same_val_count'] = same_val_count
        row['same_text_count'] = text_count.get(c['text'],1)
        if val is not None:
            key = round(val, 6)
            row['same_val_buyer'] = value_count_buyer.get(key, 0)
            row['same_val_seller'] = value_count_seller.get(key, 0)
            row['is_first_val_occ'] = int(first_val_idx.get(key, ci) == ci)
            row['is_last_val_occ'] = int(last_val_idx.get(key, ci) == ci)
            row['val_occ_pos_frac'] = (ci - first_val_idx.get(key, ci)) / max(1, last_val_idx.get(key, ci) - first_val_idx.get(key, ci))
            row['same_val_seller_flag'] = int(value_count_seller.get(key, 0) > 0)
            row['same_val_buyer_flag'] = int(value_count_buyer.get(key, 0) > 0)
        else:
            row['same_val_buyer'] = 0
            row['same_val_seller'] = 0
            row['is_first_val_occ'] = 1
            row['is_last_val_occ'] = 1
            row['val_occ_pos_frac'] = 0
            row['same_val_seller_flag'] = 0
            row['same_val_buyer_flag'] = 0
        row['same_text_buyer'] = text_count_buyer.get(c['text'], 0)
        row['same_text_seller'] = text_count_seller.get(c['text'], 0)
        row['is_first_text_occ'] = int(first_text_idx.get(c['text'], ci) == ci)
        row['is_last_text_occ'] = int(last_text_idx.get(c['text'], ci) == ci)
        # recency / order in dialogue
        row['buyer_cand_idx'] = buyer_indices.index(ci) if ci in buyer_indices else -1
        row['seller_cand_idx'] = seller_indices.index(ci) if ci in seller_indices else -1
        row['n_buyer_cands_total'] = len(buyer_indices)
        row['n_seller_cands_total'] = len(seller_indices)
        row['cand_idx_all'] = ci
        row['cand_rev_idx_all'] = len(cands) - 1 - ci
        row['cand_order_frac'] = ci / max(1, len(cands) - 1)
        if ci in buyer_indices:
            bi = buyer_indices.index(ci)
            row['buyer_rev_idx'] = len(buyer_indices) - 1 - bi
            row['buyer_order_frac'] = bi / max(1, len(buyer_indices) - 1)
            row['is_last_buyer_cand'] = int(bi == len(buyer_indices) - 1)
            row['is_first_buyer_cand'] = int(bi == 0)
        else:
            row['buyer_rev_idx'] = -1
            row['buyer_order_frac'] = 0
            row['is_last_buyer_cand'] = 0
            row['is_first_buyer_cand'] = 0
        row['is_last_any_cand'] = int(ci == len(cands) - 1)
        # alternative value scales for numbers without explicit unit
        if val is not None and val > 0:
            row['logv_x1000'] = math.log1p(val * 1000)
            row['logv_x1e6'] = math.log1p(val * 1e6)
            row['ratio_buyer_x1000'] = (val * 1000) / max_buyer if max_buyer > 0 else 0
            row['ratio_buyer_x1e6'] = (val * 1e6) / max_buyer if max_buyer > 0 else 0
            row['ratio_all_x1000'] = (val * 1000) / max_all if max_all > 0 else 0
            row['ratio_all_x1e6'] = (val * 1e6) / max_all if max_all > 0 else 0
            row['is_max_buyer_x1000'] = int(max_buyer > 0 and val * 1000 >= max_buyer - 1e-9)
            row['is_max_buyer_x1e6'] = int(max_buyer > 0 and val * 1e6 >= max_buyer - 1e-9)
            # scale chosen so value is closest to dialogue max other value
            row['best_scale_ratio'] = max(
                (val / max_all if max_all > 0 else 0),
                (val * 1000 / max_all if max_all > 0 else 0),
                (val * 1e6 / max_all if max_all > 0 else 0))
        else:
            row['logv_x1000'] = -1
            row['logv_x1e6'] = -1
            row['ratio_buyer_x1000'] = 0
            row['ratio_buyer_x1e6'] = 0
            row['ratio_all_x1000'] = 0
            row['ratio_all_x1e6'] = 0
            row['is_max_buyer_x1000'] = 0
            row['is_max_buyer_x1e6'] = 0
            row['best_scale_ratio'] = 0
        # text format
        row['cand_len'] = len(c['text'])
        row['cand_words'] = len(re.findall(r'[A-Za-zА-Яа-яЁё]+', c['text']))
        row['cand_digits'] = num_digits
        row['word_only'] = int(num_digits == 0)
        row['has_letters'] = int(cand_has_letters(c['text']))
        row['has_unit_word'] = int(cand_has_letters(c['text']) and num_digits > 0)
        row['starts_digit'] = int(c['text'][:1].isdigit())
        row['ends_punct'] = int(c['text'][-1:] in '.,!?;:')
        row['ends_period'] = int(c['text'].endswith('.'))
        row['has_dash'] = int('-' in c['text'])
        row['has_slash'] = int('/' in c['text'])
        row['has_plus'] = int('+' in c['text'])
        row['has_space_inside'] = int(any(ch.isspace() for ch in c['text'].strip()))
        row['has_comma'] = int(',' in c['text'])
        row['has_dot'] = int('.' in c['text'])
        row['has_nbsp'] = int(any(ord(ch) in (0xa0,0x202f) for ch in c['text']))
        row['has_currency_sym'] = int(any(ch in '₽$€' for ch in c['text']))
        row['has_rub'] = int('руб' in lower_c or lower_c.strip('.') in ('р','р.') or '₽' in c['text'])
        row['has_k'] = int(re.search(r'(^|[^а-яё])к([^а-яё]|$)', lower_c) is not None or lower_c.endswith('к'))
        row['has_thousand_word'] = int(any(x in lower_c for x in ['тыс','тысяч','тыщ','тыч','тысяч','тысч','тис','тыр','тым']))
        row['has_million_word'] = int(any(x in lower_c for x in ['млн','миллион','мильон','милион','лимон','лям','мил','млрд']))
        row['has_transport_short'] = int(any(x in lower_c for x in ['тр','т.р','т р']))
        row['attached_unit'] = attached
        row['space_between_unit'] = space_between
        row['space_thousands'] = has_space_th
        row['dot_thousands'] = has_dot_th
        row['comma_decimal'] = has_comma_dec
        row['pure_number'] = int(num_digits > 0 and not cand_has_letters(c['text']) and not any(ch in '₽$€' for ch in c['text']))
        # position
        row['side'] = side
        row['msg_idx'] = mi
        row['n_msgs'] = n_msgs
        row['msg_idx_frac'] = mi / max(1, n_msgs - 1)
        row['msgs_after'] = n_msgs - 1 - mi
        row['is_last_msg'] = int(mi == n_msgs - 1)
        row['is_first_msg'] = int(mi == 0)
        row['start_frac'] = a / mlen
        row['end_frac'] = b / mlen
        row['dist_to_end'] = (mlen - b) / mlen
        row['dist_from_start'] = a / mlen
        row['msg_len'] = mlen
        row['msg_words'] = len(m_words)
        row['msg_question'] = int('?' in mtext)
        row['msg_exclam'] = int('!' in mtext)
        row['msg_low'] = mtext.lower()
        # cross-message context
        prev_mi = mi - 1
        next_mi = mi + 1
        prev_mtext = (msgs[prev_mi].get('text','') or '') if prev_mi >= 0 else ''
        next_mtext = (msgs[next_mi].get('text','') or '') if next_mi < n_msgs else ''
        row['prev_msg_exists'] = int(prev_mi >= 0)
        row['next_msg_exists'] = int(next_mi < n_msgs)
        row['prev_msg_side'] = msg_sides[prev_mi] if prev_mi >= 0 else -1
        row['next_msg_side'] = msg_sides[next_mi] if next_mi < n_msgs else -1
        row['prev_msg_len'] = len(prev_mtext)
        row['next_msg_len'] = len(next_mtext)
        row['prev_msg_question'] = int('?' in prev_mtext)
        row['next_msg_question'] = int('?' in next_mtext)
        row['prev_msg_asks_price'] = stems_for(prev_mtext, STEM_GROUPS['ask_price'])
        row['next_msg_asks_price'] = stems_for(next_mtext, STEM_GROUPS['ask_price'])
        row['prev_msg_asks_price_seller'] = int(row['prev_msg_asks_price'] and row['prev_msg_side'] == 1)
        row['prev_msg_asks_price_buyer'] = int(row['prev_msg_asks_price'] and row['prev_msg_side'] == 0)
        row['reply_to_price_question'] = int(side == 0 and row['prev_msg_asks_price_seller'])
        for g, stems in STEM_GROUPS.items():
            row['prevmsg_' + g] = stems_for(prev_mtext, stems)
            row['nextmsg_' + g] = stems_for(next_mtext, stems)
        prev_vals = msg_vals.get(prev_mi, [])
        next_vals = msg_vals.get(next_mi, [])
        row['prev_msg_has_price'] = int(len(prev_vals) > 0)
        row['next_msg_has_price'] = int(len(next_vals) > 0)
        row['prev_msg_maxval_log'] = math.log1p(max(prev_vals)) if prev_vals else 0
        row['next_msg_maxval_log'] = math.log1p(max(next_vals)) if next_vals else 0
        row['ratio_prev_max'] = (val / max(prev_vals)) if (val and val > 0 and prev_vals and max(prev_vals) > 0) else 0
        row['ratio_next_max'] = (val / max(next_vals)) if (val and val > 0 and next_vals and max(next_vals) > 0) else 0
        if val is not None:
            row['cand_value_in_prevmsg'] = int(any(abs(val - x) < 1e-9 for x in prev_vals))
            row['cand_value_in_nextmsg'] = int(any(abs(val - x) < 1e-9 for x in next_vals))
        else:
            row['cand_value_in_prevmsg'] = 0
            row['cand_value_in_nextmsg'] = 0
        row['cand_text_in_prevmsg'] = int(bool(c['text']) and c['text'] in prev_mtext)
        row['cand_text_in_nextmsg'] = int(bool(c['text']) and c['text'] in next_mtext)
        row['msg_other_alnum'] = msg_other_alnum.get(mi, 1)
        row['msg_candidate_only'] = int(row['msg_other_alnum'] == 0)
        row['msg_single_candidate'] = int(per_msg_count.get(mi, 1) == 1)
        row['msg_short'] = int(len(m_words) <= 3)
        row['cand_at_msg_start'] = int(a <= 3)
        row['cand_at_msg_end'] = int(len(mtext) - b <= 3)
        # last seller message context
        ls_idx = last_seller_before[mi]
        row['last_seller_idx_diff'] = (mi - ls_idx) if ls_idx >= 0 else -1
        row['seller_asked_price_ever_before'] = seller_ask_ever_before[mi]
        if ls_idx >= 0:
            ls_text = msg_texts_lower[ls_idx]
            ls_vals = msg_vals.get(ls_idx, [])
            row['last_seller_asks_price'] = stems_for(ls_text, STEM_GROUPS['ask_price'])
            row['last_seller_has_price'] = int(len(ls_vals) > 0)
            row['last_seller_maxval_log'] = math.log1p(max(ls_vals)) if ls_vals else 0
            row['ratio_last_seller_max'] = (val / max(ls_vals)) if (val and val > 0 and ls_vals and max(ls_vals) > 0) else 0
            if val is not None:
                row['cand_value_in_last_seller'] = int(any(abs(val - x) < 1e-9 for x in ls_vals))
            else:
                row['cand_value_in_last_seller'] = 0
            row['last_seller_reply_to_ask'] = int(side == 0 and row['last_seller_asks_price'])
        else:
            row['last_seller_asks_price'] = 0
            row['last_seller_has_price'] = 0
            row['last_seller_maxval_log'] = 0
            row['ratio_last_seller_max'] = 0
            row['cand_value_in_last_seller'] = 0
            row['last_seller_reply_to_ask'] = 0
        row['n_buyer_msgs_since_seller'] = sum(1 for x in range(ls_idx + 1, mi) if msg_sides[x] == 0) if ls_idx >= 0 else mi
        row['n_seller_msgs_before'] = sum(msg_sides[:mi])
        # quantity / dimension / year cues
        next_word = nxt_words[0] if nxt_words else ''
        prev_word = prev_words[-1] if prev_words else ''
        row['next_is_qty'] = int(next_word in QTY_WORDS)
        row['prev_is_qty'] = int(prev_word in QTY_WORDS)
        row['msg_has_dimension'] = int(re.search(r'\d+\s*[xх×*]\s*\d+', mtext.lower()) is not None)
        row['cand_has_dimension'] = int(re.search(r'[xх×*]', c['text'].lower()) is not None)
        has_multiplier = int(row['has_thousand_word'] or row['has_million_word'] or row['has_k'] or row['has_transport_short'] or row['has_currency_sym'] or row['has_rub'])
        row['cand_is_year'] = int(val is not None and 1900 <= val <= 2030 and not has_multiplier)
        row['idx_in_msg'] = idx_in_msg
        row['n_cands_msg'] = per_msg_count.get(mi, 1)
        row['is_first_in_msg'] = int(idx_in_msg == 0)
        row['is_last_in_msg'] = int(idx_in_msg == per_msg_count.get(mi,1)-1)
        row['n_buyer_msgs'] = n_buyer_msgs
        row['n_seller_msgs'] = n_seller_msgs
        row['n_buyer_chars'] = len(buyer_text)
        row['n_seller_chars'] = len(seller_text)
        row['seller_after'] = sum(1 for mm in msgs[mi+1:] if mm.get('side'))
        row['buyer_after'] = sum(1 for mm in msgs[mi+1:] if not mm.get('side'))
        row['seller_after_any'] = int(row['seller_after'] > 0)
        row['msg_has_other_buyer_cands'] = per_msg_count.get(mi,1) - 1
        row['n_cands'] = n_cands
        row['n_buyer_cands'] = sum(1 for x in cands if x['side']==0)
        row['n_seller_cands'] = sum(1 for x in cands if x['side']==1)
        row['n_distinct_values'] = len(value_count)
        row['log_max_all'] = math.log1p(max_all) if max_all > 0 else 0
        row['log_max_buyer'] = math.log1p(max_buyer) if max_buyer > 0 else 0
        row['log_max_seller'] = math.log1p(max_seller) if max_seller > 0 else 0
        row['log_med_all'] = math.log1p(med_all) if med_all > 0 else 0
        row['log_min_buyer'] = math.log1p(min_buyer) if min_buyer > 0 else 0
        # vertical one-hot
        for v in VERTICALS:
            row['vert_'+v] = int(vertical == v)
        # exact prev/next token indicators
        for w in PRE_EXACT:
            row['pre_'+w] = int(w in prev_last3)
        for w in NEXT_EXACT:
            row['nxt_'+w] = int(w in nxt_first3)
        # keyword group flags for prev / next / msg
        for g, stems in STEM_GROUPS.items():
            row['prev_'+g] = stems_for(prev, stems)
            row['next_'+g] = stems_for(nxt, stems)
            row['msg_'+g] = stems_for(mtext, stems)
        # token counts in message
        row['n_numbers_msg'] = len(prices.NUM_RE.findall(mtext))
        # text field for tfidf: last 5 prev words, candidate placeholder, first 5 next words, plus whole message
        s_prev = ' '.join(prev_words[-5:])
        s_next = ' '.join(nxt_words[:5])
        row['window_text'] = s_prev + ' <cand> ' + s_next
        row['msg_text'] = mtext
        row['prev_text'] = prev[-40:]
        row['next_text'] = nxt[:40]
        row['prev_last_token'] = prev_words[-1] if prev_words else ''
        row['next_first_token'] = nxt_words[0] if nxt_words else ''
        rows.append(row)
    return rows


def build_dataframe(df, progress=False):
    import pandas as pd
    all_rows = []
    for k, (_, r) in enumerate(df.iterrows()):
        msgs = json.loads(r['payload'])
        all_rows.extend(build_dialogue(r['chat_id'], r['vertical'], r.get('target','NONE'), msgs))
        if progress and k % 2000 == 0:
            print('processed', k, flush=True)
    return pd.DataFrame(all_rows)
