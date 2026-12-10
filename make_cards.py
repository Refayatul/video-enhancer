#!/usr/bin/env python3
"""Render native 2560x1440 Quran typography cards (PangoCairo) and preview composite."""

import json
import os
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo
import cairo
from PIL import Image
import numpy as np


WIDTH = 2560
HEIGHT = 1440

CARDS = [
    {
        "id": "29_45a", "start": 0.00, "end": 16.66, "ref": "29:45",
        "ar": "ٱتْلُ مَآ أُوحِىَ إِلَيْكَ مِنَ ٱلْكِتَٰبِ وَأَقِمِ ٱلصَّلَوٰةَ ۖ إِنَّ ٱلصَّلَوٰةَ تَنْهَىٰ عَنِ ٱلْفَحْشَآءِ وَٱلْمُنكَرِ ۗ",
        "en": "Recite, [O Muhammad], what has been revealed to you of the Book and establish prayer. Indeed, prayer prohibits immorality and wrongdoing.",
    },
    {
        "id": "29_45b", "start": 16.66, "end": 24.92, "ref": "29:45",
        "ar": "وَلَذِكْرُ ٱللَّهِ أَكْبَرُ ۗ وَٱللَّهُ يَعْلَمُ مَا تَصْنَعُونَ ﴿٤٥﴾",
        "en": "And the remembrance of Allah is greater. And Allah knows that which you do.",
    },
    {
        "id": "29_46a", "start": 24.92, "end": 38.32, "ref": "29:46",
        "ar": "وَلَا تُجَٰدِلُوٓا۟ أَهْلَ ٱلْكِتَٰبِ إِلَّا بِٱلَّتِى هِىَ أَحْسَنُ إِلَّا ٱلَّذِينَ ظَلَمُوا۟ مِنْهُمْ ۖ",
        "en": "And do not argue with the People of the Scripture except in a way that is best, except for those who commit injustice among them,",
    },
    {
        "id": "29_46b", "start": 38.32, "end": 61.18, "ref": "29:46",
        "ar": "وَقُولُوٓا۟ ءَامَنَّا بِٱلَّذِىٓ أُنزِلَ إِلَيْنَا وَأُنزِلَ إِلَيْكُمْ",
        "en": "And say, \"We believe in that which has been revealed to us and revealed to you.\"",
    },
    {
        "id": "29_46c", "start": 61.18, "end": 68.32, "ref": "29:46",
        "ar": "وَإِلَٰهُنَا وَإِلَٰهُكُمْ وَٰحِدٌۭ وَنَحْنُ لَهُۥ مُسْلِمُونَ ﴿٤٦﴾",
        "en": "And our God and your God is one; and we are Muslims [in submission] to Him.",
    },
    {
        "id": "29_47a", "start": 68.32, "end": 82.36, "ref": "29:47",
        "ar": "وَكَذَٰلِكَ أَنزَلْنَآ إِلَيْكَ ٱلْكِتَٰبَ ۚ فَٱلَّذِينَ ءَاتَيْنَٰهُمُ ٱلْكِتَٰبَ يُؤْمِنُونَ بِهِۦ ۖ",
        "en": "And thus We have sent down to you the Qur'an. And those to whom We [previously] gave the Scripture believe in it.",
    },
    {
        "id": "29_47b", "start": 82.36, "end": 97.32, "ref": "29:47",
        "ar": "وَمِنْ هَٰٓؤُلَآءِ مَن يُؤْمِنُ بِهِۦ ۚ وَمَا يَجْحَدُ بِـَٔايَٰتِنَآ إِلَّا ٱلْكَٰفِرُونَ ﴿٤٧﴾",
        "en": "And among these [people of Makkah] are those who believe in it. And none reject Our verses except the disbelievers.",
    },
    {
        "id": "29_48", "start": 97.32, "end": 113.32, "ref": "29:48",
        "ar": "وَمَا كُنتَ تَتْلُوا۟ مِن قَبْلِهِۦ مِن كِتَٰبٍۢ وَلَا تَخُطُّهُۥ بِيَمِينِكَ ۖ إِذًۭا لَّٱرْتَابَ ٱلْمُبْطِلُونَ ﴿٤٨﴾",
        "en": "And you did not recite before it any scripture, nor did you inscribe one with your right hand. Otherwise the falsifiers would have had [cause for] doubt.",
    },
    {
        "id": "29_49", "start": 113.32, "end": 133.80, "ref": "29:49",
        "ar": "بَلْ هُوَ ءَايَٰتٌۢ بَيِّنَٰتٌۭ فِى صُدُورِ ٱلَّذِينَ أُوتُوا۟ ٱلْعِلْمَ ۚ وَمَا يَجْحَدُ بِـَٔايَٰتِنَآ إِلَّا ٱلظَّٰلِمُونَ ﴿٤٩﴾",
        "en": "Rather, the Qur'an is distinct verses [preserved] within the breasts of those who have been given knowledge. And none reject Our verses except the wrongdoers.",
    },
    {
        "id": "29_50a", "start": 134.50, "end": 143.92, "ref": "29:50",
        "ar": "وَقَالُوا۟ لَوْلَآ أُنزِلَ عَلَيْهِ ءَايَٰتٌۭ مِّن رَّبِّهِۦ ۖ",
        "en": "But they say, \"Why are not signs sent down to him from his Lord?\"",
    },
    {
        "id": "29_50b", "start": 143.92, "end": 156.10, "ref": "29:50",
        "ar": "قُلْ إِنَّمَا ٱلْءَايَٰتُ عِندَ ٱللَّهِ وَإِنَّمَآ أَنَا۠ نَذِيرٌۭ مُّبِينٌ ﴿٥٠﴾",
        "en": "Say, \"The signs are only with Allah, and I am only a clear warner.\"",
    },
    {
        "id": "29_51", "start": 156.10, "end": 177.38, "ref": "29:51",
        "ar": "أَوَلَمْ يَكْفِهِمْ أَنَّآ أَنزَلْنَا عَلَيْكَ ٱلْكِتَٰبَ يُتْلَىٰ عَلَيْهِمْ ۚ إِنَّ فِى ذَٰلِكَ لَرَحْمَةًۭ وَذِكْرَىٰ لِقَوْمٍۢ يُؤْمِنُونَ ﴿٥١﴾",
        "en": "And is it not sufficient for them that We revealed to you the Book which is recited to them? Indeed in that is a mercy and reminder for a people who believe.",
    },
    {
        "id": "29_52a", "start": 177.38, "end": 189.04, "ref": "29:52",
        "ar": "قُلْ كَفَىٰ بِٱللَّهِ بَيْنِى وَبَيْنَكُمْ شَهِيدًۭا ۖ يَعْلَمُ مَا فِى ٱلسَّمَٰوَٰتِ وَٱلْأَرْضِ ۗ",
        "en": "Say, \"Sufficient is Allah between me and you as Witness. He knows what is in the heavens and earth.\"",
    },
    {
        "id": "29_52b", "start": 189.04, "end": 200.30, "ref": "29:52",
        "ar": "وَٱلَّذِينَ ءَامَنُوا۟ بِٱلْبَٰطِلِ وَكَفَرُوا۟ بِٱللَّهِ أُو۟لَٰٓئِكَ هُمُ ٱلْخَٰسِرُونَ ﴿٥٢﴾",
        "en": "And they who have believed in falsehood and disbelieved in Allah — it is those who are the losers.",
    },
    {
        "id": "29_53a", "start": 200.30, "end": 214.82, "ref": "29:53",
        "ar": "وَيَسْتَعْجِلُونَكَ بِٱلْعَذَابِ ۚ وَلَوْلَآ أَجَلٌۭ مُّسَمًّۭى لَّجَآءَهُمُ ٱلْعَذَابُ",
        "en": "And they urge you to hasten the punishment. And if not for [the decree of] a specified term, punishment would have reached them.",
    },
    {
        "id": "29_53b", "start": 214.82, "end": 224.20, "ref": "29:53",
        "ar": "وَلَيَأْتِيَنَّهُم بَغْتَةًۭ وَهُمْ لَا يَشْعُرُونَ ﴿٥٣﴾",
        "en": "But it will surely come to them suddenly while they perceive not.",
    },
    {
        "id": "29_54", "start": 224.80, "end": 234.70, "ref": "29:54",
        "ar": "يَسْتَعْجِلُونَكَ بِٱلْعَذَابِ وَإِنَّ جَهَنَّمَ لَمُحِيطَةٌۢ بِٱلْكَٰفِرِينَ ﴿٥٤﴾",
        "en": "They urge you to hasten the punishment. And indeed, Hell will be encompassing of the disbelievers.",
    },
    {
        "id": "29_55", "start": 235.00, "end": 250.66, "ref": "29:55",
        "ar": "يَوْمَ يَغْشَىٰهُمُ ٱلْعَذَابُ مِن فَوْقِهِمْ وَمِن تَحْتِ أَرْجُلِهِمْ وَيَقُولُ ذُوقُوا۟ مَا كُنتُمْ تَعْمَلُونَ ﴿٥٥﴾",
        "en": "On the Day the punishment will cover them from above them and from below their feet and it is said, \"Taste [the result of] what you used to do.\"",
    },
    {
        "id": "29_56", "start": 250.66, "end": 264.00, "ref": "29:56",
        "ar": "يَٰعِبَادِىَ ٱلَّذِينَ ءَامَنُوٓا۟ إِنَّ أَرْضِى وَٰسِعَةٌۭ فَإِيَّٰىَ فَٱعْبُدُونِ ﴿٥٦﴾",
        "en": "O My servants who have believed, indeed My earth is spacious, so worship only Me.",
    },
    {
        "id": "29_57", "start": 264.30, "end": 276.00, "ref": "29:57",
        "ar": "كُلُّ نَفْسٍۢ ذَآئِقَةُ ٱلْمَوْتِ ۖ ثُمَّ إِلَيْنَا تُرْجَعُونَ ﴿٥٧﴾",
        "en": "Every soul will taste death. Then to Us will you be returned.",
    },
    {
        "id": "29_58a", "start": 276.70, "end": 295.62, "ref": "29:58",
        "ar": "وَٱلَّذِينَ ءَامَنُوا۟ وَعَمِلُوا۟ ٱلصَّٰلِحَٰتِ لَنُبَوِّئَنَّهُم مِّنَ ٱلْجَنَّةِ غُرَفًۭا تَجْرِى مِن تَحْتِهَا ٱلْأَنْهَٰرُ خَٰلِدِينَ فِيهَا ۚ",
        "en": "And those who have believed and done righteous deeds — We will surely assign to them of Paradise [elevated] chambers beneath which rivers flow, wherein they abide eternally.",
    },
    {
        "id": "29_58b", "start": 295.62, "end": 299.94, "ref": "29:58",
        "ar": "نِعْمَ أَجْرُ ٱلْعَٰمِلِينَ ﴿٥٨﴾",
        "en": "Excellent is the reward of the [righteous] workers.",
    },
    {
        "id": "29_59", "start": 299.94, "end": 309.75, "ref": "29:59",
        "ar": "ٱلَّذِينَ صَبَرُوا۟ وَعَلَىٰ رَبِّهِمْ يَتَوَكَّلُونَ ﴿٥٩﴾",
        "en": "Who have been patient and upon their Lord rely.",
    },
]


def render_static_chrome(out_path: str) -> None:
    """Render permanent top gradient + bottom atmospheric gradient + Surah header bar."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
    ctx = cairo.Context(surf)

    # Top subtle dark gradient for header legibility
    top_grad = cairo.LinearGradient(0, 0, 0, 220)
    top_grad.add_color_stop_rgba(0.0, 0.03, 0.03, 0.04, 0.62)
    top_grad.add_color_stop_rgba(1.0, 0.03, 0.03, 0.04, 0.0)
    ctx.set_source(top_grad)
    ctx.rectangle(0, 0, WIDTH, 220)
    ctx.fill()

    # Bottom smooth atmospheric gradient scrim for verse legibility
    bot_grad = cairo.LinearGradient(0, 760, 0, HEIGHT)
    bot_grad.add_color_stop_rgba(0.0, 0.02, 0.02, 0.03, 0.0)
    bot_grad.add_color_stop_rgba(0.45, 0.02, 0.02, 0.03, 0.45)
    bot_grad.add_color_stop_rgba(1.0, 0.02, 0.02, 0.03, 0.84)
    ctx.set_source(bot_grad)
    ctx.rectangle(0, 760, WIDTH, HEIGHT - 760)
    ctx.fill()

    # Subtle Surah header at top
    layout = PangoCairo.create_layout(ctx)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_width(WIDTH * Pango.SCALE)
    font_desc = Pango.FontDescription("Amiri Quran, Noto Naskh Arabic, Noto Sans 22")
    layout.set_font_description(font_desc)
    layout.set_markup(
        '<span foreground="#E6CE9A" alpha="90%">سُورَةُ الْعَنْكَبُوتِ</span>'
        '<span foreground="#CCCCCC" alpha="75%">   •   SURAH AL-ANKABUT (29:45–59)</span>'
    )
    _, logical = layout.get_pixel_extents()
    ctx.move_to(0, 44)
    PangoCairo.show_layout(ctx, layout)

    # Thin gold accent rule under header
    cx = WIDTH / 2.0
    rule_grad = cairo.LinearGradient(cx - 220, 0, cx + 220, 0)
    rule_grad.add_color_stop_rgba(0.0, 0.85, 0.72, 0.42, 0.0)
    rule_grad.add_color_stop_rgba(0.5, 0.85, 0.72, 0.42, 0.45)
    rule_grad.add_color_stop_rgba(1.0, 0.85, 0.72, 0.42, 0.0)
    ctx.set_source(rule_grad)
    ctx.rectangle(cx - 220, 108, 440, 2)
    ctx.fill()

    surf.write_to_png(out_path)


def render_verse_card(card: dict, out_path: str, arabic_font: str = "Amiri Quran, Noto Naskh Arabic") -> None:
    """Render a single transparent RGBA verse card centered in the lower third."""
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, WIDTH, HEIGHT)
    ctx = cairo.Context(surf)

    max_w = 2040
    x_left = (WIDTH - max_w) // 2

    # Arabic layout
    ar_layout = PangoCairo.create_layout(ctx)
    ar_layout.set_alignment(Pango.Alignment.CENTER)
    ar_layout.set_width(max_w * Pango.SCALE)
    ar_layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    ar_layout.set_spacing(10 * Pango.SCALE)
    ar_font = Pango.FontDescription(f"{arabic_font} 44")
    ar_layout.set_font_description(ar_font)
    ar_layout.set_text(card["ar"], -1)
    _, ar_ext = ar_layout.get_pixel_extents()
    ar_h = ar_ext.height

    # English layout
    en_layout = PangoCairo.create_layout(ctx)
    en_layout.set_alignment(Pango.Alignment.CENTER)
    en_layout.set_width(1880 * Pango.SCALE)
    en_layout.set_wrap(Pango.WrapMode.WORD)
    en_layout.set_spacing(6 * Pango.SCALE)
    en_font = Pango.FontDescription("Noto Sans 23")
    en_layout.set_font_description(en_font)
    en_layout.set_text(card["en"], -1)
    _, en_ext = en_layout.get_pixel_extents()
    en_h = en_ext.height

    # Ref badge layout
    ref_layout = PangoCairo.create_layout(ctx)
    ref_layout.set_alignment(Pango.Alignment.CENTER)
    ref_layout.set_width(max_w * Pango.SCALE)
    ref_font = Pango.FontDescription("Noto Sans Bold 15")
    ref_layout.set_font_description(ref_font)
    ref_layout.set_text(f"AL-ANKABUT  •  {card['ref']}", -1)
    _, ref_ext = ref_layout.get_pixel_extents()
    ref_h = ref_ext.height

    gap_ar_rule = 20
    gap_rule_en = 20
    gap_en_ref = 16
    total_h = ar_h + gap_ar_rule + 2 + gap_rule_en + en_h + gap_en_ref + ref_h
    bottom_margin = 58
    y_start = HEIGHT - bottom_margin - total_h

    # Soft shadow behind Arabic
    for dx, dy, alpha in [(0, 3, 0.70), (0, 6, 0.35)]:
        ctx.save()
        ctx.set_source_rgba(0, 0, 0, alpha)
        ctx.move_to(x_left + dx, y_start + dy)
        PangoCairo.show_layout(ctx, ar_layout)
        ctx.restore()

    # Main warm ivory-gold Arabic text
    ctx.save()
    ctx.set_source_rgba(0.97, 0.91, 0.76, 0.98)
    ctx.move_to(x_left, y_start)
    PangoCairo.show_layout(ctx, ar_layout)
    ctx.restore()

    # Delicate gold divider
    y_rule = y_start + ar_h + gap_ar_rule
    cx = WIDTH / 2.0
    div_grad = cairo.LinearGradient(cx - 140, 0, cx + 140, 0)
    div_grad.add_color_stop_rgba(0.0, 0.88, 0.75, 0.45, 0.0)
    div_grad.add_color_stop_rgba(0.5, 0.88, 0.75, 0.45, 0.65)
    div_grad.add_color_stop_rgba(1.0, 0.88, 0.75, 0.45, 0.0)
    ctx.set_source(div_grad)
    ctx.rectangle(cx - 140, y_rule, 280, 2)
    ctx.fill()

    # English shadow + text
    y_en = y_rule + 2 + gap_rule_en
    en_x = (WIDTH - 1880) // 2
    ctx.save()
    ctx.set_source_rgba(0, 0, 0, 0.75)
    ctx.move_to(en_x, y_en + 2)
    PangoCairo.show_layout(ctx, en_layout)
    ctx.restore()

    ctx.save()
    ctx.set_source_rgba(0.93, 0.94, 0.96, 0.94)
    ctx.move_to(en_x, y_en)
    PangoCairo.show_layout(ctx, en_layout)
    ctx.restore()

    # Verse reference label
    y_ref = y_en + en_h + gap_en_ref
    ctx.save()
    ctx.set_source_rgba(0.84, 0.73, 0.48, 0.78)
    ctx.move_to(x_left, y_ref)
    PangoCairo.show_layout(ctx, ref_layout)
    ctx.restore()

    surf.write_to_png(out_path)


if __name__ == "__main__":
    os.makedirs("preview_out", exist_ok=True)
    render_static_chrome("preview_out/chrome.png")
    render_verse_card(CARDS[0], "preview_out/card_0.png", arabic_font="Amiri Quran")
    bg = Image.open("/home/kai/.gemini/antigravity/brain/3e93693c-8f8f-4524-a1cc-e65ef8ace6c8/scratch/bench_results/bench-nomos2x_blend/nomos2x_blend_t15.png").convert("RGBA")
    chrome = Image.open("preview_out/chrome.png").convert("RGBA")
    card = Image.open("preview_out/card_0.png").convert("RGBA")
    comp = Image.alpha_composite(Image.alpha_composite(bg, chrome), card).convert("RGB")
    comp.save("preview_out/composite_preview.png")
    print("Saved preview_out/composite_preview.png")
