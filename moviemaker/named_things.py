"""翻訳モデルが知らない物の名前を、よく知られた似た物に置き換えて訳し、英文で元の物に戻す。

「天ぷら」は broom、「障子」は disabled child、「こたつ」は stick と訳され、頼んでいない物が映る。
名前だけを英語で差し込むと、翻訳モデルは文の残りまで崩す。そこで「鳥居の前に立つ」を「門の前に立つ」と訳し、gate を torii gate に戻す。
置き換える物は、同じ使われ方（食べる、着る、たたく、咲く）をし、いつも同じ英語になる物を選ぶ。
"""
import re

# 置き換える物。(日本語, その訳)
_GATE, _TABLE, _CAT, _VERANDA = ("門", "gates?|doors?"), ("テーブル", "tables?"), ("猫", "cats?"), ("ベランダ", "verandas?|balcon(?:y|ies)|porch(?:es)?")
_LAMP, _MILL, _FLAG, _BELL = ("ランプ", "lamps?"), ("風車", "windmills?"), ("旗", "flags?"), ("ベル", "bells?")
_CAKE, _COOKIE, _SANDWICH = ("ケーキ", "cakes?"), ("クッキー", "cookies?|biscuits?"), ("サンドイッチ", "sandwich(?:es)?")
_ICE, _NOODLES, _SOUP, _COFFEE = ("アイスクリーム", "ice[- ]?creams?"), ("ラーメン", "ramen(?: noodles?)?"), ("スープ", "soups?"), ("コーヒー", "coffees?")
_APPLE, _PIZZA, _SAUSAGE, _POT = ("りんご", "apples?"), ("ピザ", "pizzas?"), ("ソーセージ", "sausages?"), ("ティーポット", "tea ?pots?")
_TULIP, _ROSE, _PINE, _WHEAT = ("チューリップ", "tulips?(?: flowers?)?"), ("バラ", "roses?(?: flowers?)?"), ("松", "pines?"), ("小麦", "wheat")
_BUTTERFLY, _BEE, _PANDA, _SEAL = ("蝶", "butterfl(?:y|ies)"), ("蜂", "bees?|wasps?"), ("パンダ", "pandas?"), ("アザラシ", "seals?")
_SHARK, _SPARROW, _FROG, _DEMON = ("サメ", "sharks?"), ("スズメ", "sparrows?"), ("カエル", "frogs?"), ("鬼", "demons?|ogres?|devils?")
_SCOOTER, _CARRIAGE, _TRACTOR = ("スクーター", "scooters?"), ("馬車", "carriages?|wagons?|coach(?:es)?"), ("トラクター", "tractors?")
_WINDOW, _CURTAIN, _CUSHION, _TENT = ("窓", "windows?"), ("カーテン", "curtains?"), ("クッション", "cushions?"), ("テント", "tents?")
_VASE, _DOLL, _BALL, _PLANE = ("花瓶", "vases?"), ("人形", "dolls?|puppets?"), ("ボール", "balls?"), ("紙飛行機", "paper (?:air)?planes?")
_PIANO, _GUITAR, _FLUTE = ("ピアノ", "pianos?"), ("ギター", "guitars?"), ("フルート", "flutes?")
_BAG, _UNIFORM, _APRON, _ARMOR = ("リュック", "backpacks?|rucksacks?"), ("制服", "uniforms?"), ("エプロン", "aprons?"), ("鎧", "armou?rs?")
_KNIFE, _UMBRELLA, _SHOE, _KIMONO = ("ナイフ", "knife|knives"), ("傘", "umbrellas?"), ("靴", "shoes?"), ("着物", "kimonos?|dress(?:es)?|clothes")
_PAINTER, _DANCER, _WRESTLER, _NUN = ("画家", "painters?|artists?"), ("ダンサー", "dancers?"), ("レスラー", "wrestlers?|resslers?(?:'s)?"), ("修道女", "nuns?")
_FIREWORK = ("花火", "fireworks?")

# 漢字の名前は、ほかの熟語（「椿油」「大柿市」）の一部でないときだけ
_ALONE = "(?<![一-鿿]){}(?![一-鿿])"
# (指示の名前, 置き換える物の候補, 英語の名前)。候補は、指示に無い最初の物を使う
_NAMES = tuple((re.compile(name), proxies, english) for name, proxies, english in (
    ("鳥居", (_GATE, ("橋", "bridges?")), "torii gate"), ("こたつ|コタツ|炬燵", (_TABLE,), "kotatsu table"), ("三毛猫", (_CAT,), "calico cat"),
    ("縁側", (_VERANDA,), "wooden veranda"), ("提灯|ちょうちん", (_LAMP,), "paper lantern"), ("灯籠|灯篭", (_LAMP,), "Japanese lantern"),
    ("観覧車", (_MILL,), "Ferris wheel"), ("(?:こい|鯉)のぼり", (_FLAG,), "koi carp streamer"), ("風鈴", (_BELL,), "wind chime"),
    ("障子", (_WINDOW,), "shoji paper screen"), ("暖簾|のれん", (_CURTAIN,), "noren curtain"), ("座布団", (_CUSHION,), "floor cushion"),
    ("かまくら(?=の中|の前|の横|を作|を|で|に|が|と)", (_TENT,), "snow igloo"), ("門松", (_VASE,), "kadomatsu bamboo decoration"),
    ("(?<!雪)(?:だるま|達磨)(?!さん)", (_DOLL,), "red daruma doll"), ("招き猫", (_DOLL,), "lucky cat figurine"),
    ("けん玉", (_BALL,), "kendama toy"), ("竹(?:とんぼ|トンボ)", (_PLANE,), "bamboo-copter toy"), ("神輿|みこし", (_CARRIAGE,), "portable shrine"),
    ("たこ焼き|たこやき", (_COOKIE,), "takoyaki octopus ball"), ("お好み焼き", (_PIZZA,), "okonomiyaki pancake"), ("焼き鳥", (_SAUSAGE,), "yakitori skewer"),
    ("おにぎり|おむすび", (_SANDWICH,), "onigiri rice ball"), ("天ぷら|天麩羅", (_SANDWICH, _COOKIE), "tempura"), ("餃子", (_COOKIE, _SANDWICH), "gyoza dumpling"),
    ("大福", (_CAKE,), "daifuku mochi"), ("桜餅", (_CAKE,), "sakura mochi"), ("かき氷", (_ICE,), "shaved ice"),
    ("綿あめ|綿飴|わたあめ|綿菓子", (_ICE, _CAKE), "cotton candy"), ("りんご飴", (_ICE, _CAKE), "candy apple"),
    ("焼きそば|焼そば", (_NOODLES,), "yakisoba noodles"), ("牛丼", (_NOODLES,), "beef rice bowl"), ("すき焼き", (_SOUP,), "sukiyaki hot pot"),
    ("抹茶(?!色|アイス|ラテ|ケーキ|味)", (_COFFEE,), "matcha green tea"), ("(?:みかん|ミカン)(?!色|箱)", (_APPLE,), "mandarin orange"), ("急須", (_POT,), "Japanese teapot"), (_ALONE.format("柿"), (_APPLE,), "persimmon"),
    ("銀杏|イチョウ", (_PINE,), "ginkgo"), ("紫陽花|あじさい|アジサイ", (_TULIP, _ROSE), "hydrangea"), ("藤の花", (_TULIP, _ROSE), "wisteria flower"),
    ("彼岸花|曼珠沙華", (_TULIP, _ROSE), "red spider lily"), (_ALONE.format("椿") + "(?:の花)?", (_TULIP, _ROSE), "camellia flower"),
    ("コスモス", (_TULIP, _ROSE), "cosmos flower"), ("すすき|ススキ", (_WHEAT,), "pampas grass"),
    ("(?<![ァ-ヶー])セミ(?![ァ-ヶー])|" + _ALONE.format("蝉"), (_BUTTERFLY, _BEE), "cicada"), ("(?<![ァ-ヶー])トンボ", (_BUTTERFLY, _BEE), "dragonfly"),
    (_ALONE.format("蛍") + "|(?<![ァ-ヶー])ホタル(?![ァ-ヶー])", (_BUTTERFLY, _BEE), "firefly"),
    ("レッサーパンダ", (_PANDA,), "red panda"), ("ラッコ", (_SEAL,), "sea otter"), ("カピバラ", (_SEAL,), "capybara"),
    ("ジンベエザメ|ジンベイザメ", (_SHARK,), "whale shark"), ("シマエナガ", (_SPARROW,), "white long-tailed tit"),
    ("河童|カッパ(?=[がはのをと])", (_FROG,), "kappa water creature"), ("天狗", (_DEMON,), "tengu"),
    ("原付|原チャリ", (_SCOOTER,), "moped"), ("人力車", (_CARRIAGE,), "rickshaw"), ("ショベルカー|パワーショベル", (_TRACTOR,), "excavator"),
    ("三味線", (_GUITAR, _PIANO), "shamisen"), ("和?太鼓", (_PIANO, _GUITAR), "taiko drum"), ("尺八", (_FLUTE,), "shakuhachi bamboo flute"),
    ("ランドセル", (_BAG,), "Japanese school backpack"), ("セーラー服", (_UNIFORM,), "sailor school uniform"), ("学ラン", (_UNIFORM,), "black school uniform"),
    ("割烹着", (_APRON,), "white Japanese apron"), ("甲冑", (_ARMOR,), "samurai armor"), ("手裏剣", (_KNIFE,), "shuriken throwing star"),
    ("扇子", (_UMBRELLA,), "folding fan"), ("うちわ|団扇", (_UMBRELLA,), "round paper fan"), ("番傘|和傘", (_UMBRELLA,), "Japanese paper umbrella"),
    ("下駄", (_SHOE,), "wooden geta sandal"), ("草履", (_SHOE,), "Japanese zori sandal"), ("浴衣", (_KIMONO,), "yukata"), ("和服", (_KIMONO,), "kimono"),
    ("書道家", (_PAINTER,), "calligrapher"), ("舞妓(?![がは、も]*(?:舞|踊))", (_DANCER,), "maiko geisha"), ("芸者", (_DANCER,), "geisha"), ("力士|お相撲さん", (_WRESTLER,), "sumo wrestler"),
    ("巫女", (_NUN,), "shrine maiden"), ("線香花火", (_FIREWORK,), "sparkler")))
_NO_PLURAL = re.compile(r"(?:noodles|ice|candy|tea|mochi|grass|armor|tempura|tengu|geisha|shamisen|yukata|sukiyaki hot pot)$")
_MASS = {"ramen", "soup", "wheat", "coffee", "ice cream", "ice-cream", "armor", "armour"}  # 1 つでも a の付かない語


def lend(text):
    """名前を、よく知られた物に置き換える。(置き換えた文, 戻し方の一覧) を返す。

    同じ物に 2 つの名前を置き換えると、戻すときに見分けられない。使える候補が無い名前は、そのままにする。
    """
    back = []
    for name, proxies, english in _NAMES:
        if not name.search(text):
            continue
        for japanese, word in proxies:
            if japanese not in name.sub("", text):
                text = name.sub(japanese, text)
                back.append((word, english))
                break
    return text, back


def give_back(translated, back):
    """英文の、置き換えた物を、元の物の英語に戻す。英文から落ちていれば、終わりに足す。"""
    for word, english in back:
        def named(match):
            thing, article = match["thing"].lower(), match["article"] or ""
            plural = thing.endswith(("s", "ves")) and not thing.startswith("glass")
            made = english
            if plural and not _NO_PLURAL.search(english):
                made = english[:-1] + "ies" if re.search("[^aeiou]y$", english) else english + "s"
            if article.strip().lower() in ("a", "an"):
                if _NO_PLURAL.search(english) and not english.endswith(("tengu", "geisha", "shamisen", "yukata", "pot")):
                    article = "Some " if article[0] == "A" else "some "
                else:
                    article = article[0] + ("n " if re.match("[aeiou]", english, re.I) else " ")
            elif made is english and thing in _MASS and not _NO_PLURAL.search(english) and not match["held"]:
                made = ("an " if re.match("[aeiou]", english, re.I) else "a ") + english
            if not article and match.start() == 0 and match["thing"][0].isupper():
                made = made[0].upper() + made[1:]
            return (match["held"] or "") + article + made
        translated, count = re.subn(rf"\b(?P<held>(?:the|his|her|its|their|my|your|this|that|some|of) )?(?P<article>an? )?(?P<thing>{word})\b", named, translated, flags=re.I)
        if not count:
            translated = translated.rstrip(" .") + ", " + english
    return translated
