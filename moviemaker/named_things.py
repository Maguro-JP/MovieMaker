"""翻訳モデルが知らない物の名前を、よく知られた似た物に置き換えて訳し、英文で元の物に戻す。

「天ぷら」は broom、「障子」は disabled child、「こたつ」は stick と訳され、頼んでいない物が映る。
名前だけを英語で差し込むと、翻訳モデルは文の残りまで崩す。そこで「鳥居の前に立つ」を「門の前に立つ」と訳し、gate を torii gate に戻す。
置き換える物は、同じ使われ方（食べる、着る、たたく、咲く）をし、いつも同じ英語になる物を選ぶ。
"""
import re

# 置き換える物。(日本語, その訳)
_GATE, _TABLE, _CAT, _VERANDA = ("門", "gates?|doors?"), ("テーブル", "tables?"), ("猫", "cats?"), ("ベランダ", "verandas?|balcon(?:y|ies)|porch(?:es)?")
_LAMP, _MILL, _FLAG, _BELL = ("ランプ", "lamps?"), ("風車", "wind(?:mill|wheel)s?"), ("旗", "flags?"), ("ベル", "bells?")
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
_BAG, _UNIFORM, _SKIRT, _SWEATER, _ARMOR = ("リュック", "backpacks?|rucksacks?"), ("制服", "uniforms?"), ("スカート", "skirt(?:s|ed)?"), ("セーター", "sweaters?"), ("鎧", "armou?rs?")
_KNIFE, _UMBRELLA, _SHOE, _KIMONO = ("ナイフ", "knife|knives"), ("傘", "umbrellas?"), ("靴", "shoes?"), ("着物", "kimonos?|dress(?:es)?|clothes")
_PAINTER, _DANCER, _WRESTLER, _NUN = ("画家", "painters?|artists?"), ("ダンサー", "dancers?"), ("レスラー", "wrestlers?|resslers?(?:'s)?"), ("修道女", "nuns?")
_FIREWORK = ("花火", "fireworks?")
_LIZARD, _FOX, _BEAR, _DOG, _BEETLE = ("トカゲ", "lizards?"), ("キツネ", "fox(?:es)?"), ("クマ", "bears?"), ("犬", "dogs?"), ("カブトムシ", "beetles?")
_EAGLE, _TUNA, _GOLDFISH, _GRAPE, _CORN = ("ワシ", "eagles?"), ("マグロ", "tunas?"), ("金魚", "goldfish(?:es)?"), ("ぶどう", "grapes?"), ("トウモロコシ", "corn")
_SUSHI, _MUG, _DISH, _FLOWERPOT = ("寿司", "sushi"), ("マグカップ", "mugs?"), ("皿", "plates?|dish(?:es)?"), ("花瓶", "vases?")
_BALLOON, _BUS, _BENCH, _SIGN = ("気球", "(?:hot[- ]air )?balloons?"), ("バス", "bus(?:es)?"), ("ベンチ", "bench(?:es)?"), ("看板", "signs?|signboards?|billboards?")
_CITIES = (("東京", "Tokyo(?: City)?"), ("大阪", "Osaka(?: City)?"), ("京都", "Kyoto(?: City)?"))
_TOWER, _LIBRARY, _CHURCH = ("塔", "towers?"), ("図書館", "librar(?:y|ies)"), ("教会", "church(?:es)?")
_WITCH, _DOCTOR, _PRIEST = ("魔女", "witch(?:es)?"), ("医者", "doctors?"), ("僧侶", "priests?|monks?")

# 漢字の名前は、ほかの熟語（「椿油」「大柿市」）の一部でないときだけ
_ALONE = "(?<![一-鿿]){}(?![一-鿿])"
# (指示の名前, 置き換える物の候補, 英語の名前)。候補は、指示に無い最初の物を使う
# 遊びと行事の (名前, 「〜をする」の英語, 名前だけのときの英語)。「餅つき」は caress、「綱引き」は rope、「居眠り」は doesn't sleep と訳される
_PLAYS = (
    ("餅つき|餅搗き|もちつき", "pound rice cake with a wooden mallet in a large mortar", "rice cake pounding with a wooden mallet"), ("雪合戦", "throw snowballs", "snowball fight"),
    ("潮干狩り", "dig for clams on the beach", "clam digging on the beach"), ("綱引き", "pull a thick rope in a tug of war", "tug of war"),
    ("盆踊り", "dance in a circle in yukata around a wooden stage with paper lanterns", "Bon dance in a circle around a wooden stage with paper lanterns"), ("卓球", "play table tennis", "table tennis"),
    ("金魚すくい|金魚掬い", "scoop goldfish with a small paper net", "goldfish scooping with a paper net"), ("(?:お)?花見", "have a picnic under the cherry blossoms", "picnic under the cherry blossoms"),
    ("羽根つき|羽根突き", "play hanetsuki with wooden paddles", "hanetsuki with wooden paddles"), ("田植え", "plant rice seedlings in a paddy field", "rice planting"),
    ("豆まき|豆撒き", "throw roasted beans", "bean throwing"), ("かるた|カルタ", "play karuta cards", "karuta cards"), ("栗拾い", "gather chestnuts", "chestnut gathering"),
    ("紅葉狩り", "admire the autumn leaves", "autumn leaf viewing"), ("スイカ割り|西瓜割り", "hit a watermelon with a stick while blindfolded", "watermelon splitting with a stick"),
    ("肩車", "ride on the shoulders", "shoulder ride"), ("おんぶ", "ride piggyback", "piggyback ride"), ("書道", "write calligraphy with a brush", "brush calligraphy"),
    ("茶道|茶の湯", "whisk matcha in a tea ceremony", "Japanese tea ceremony"), ("弓道", "shoot an arrow with a Japanese bow", "Japanese archery"), ("将棋", "play shogi", "shogi board game"), ("囲碁", "play the board game Go", "board game Go"),
    ("玉入れ", "toss balls into a high basket", "ball toss into a high basket"), ("騎馬戦", "ride on teammates in a mock cavalry battle", "mock cavalry battle"),
    ("初詣", "pray at a shrine on New Year", "New Year shrine visit"), ("(?:そば|蕎麦)打ち", "knead soba dough", "soba making"), ("ラジオ体操", "do morning exercises with raised arms", "morning exercises"),
    ("虫[取捕]り", "catch insects with a net", "insect catching with a net"), ("射的", "shoot a toy gun at a festival stall", "festival shooting gallery"), ("輪投げ", "toss rings onto pegs", "ring toss"),
    ("(?:日向|ひなた)ぼっこ", "bask in the sun", "basking in the sun"), ("居眠り", "doze off", "dozing off"), ("雨宿り", "take shelter from the rain under the eaves", "shelter from the rain"),
    ("水切り", "skip stones on the water", "stone skipping on the water"), ("シャボン玉遊び|しゃぼん玉遊び", "blow soap bubbles", "blowing soap bubbles"))
_GAMES = (("テニス", "tennis"), ("サッカー", "(?:soccer|football)"))
# 犬と猫の種類。マルチーズは mar cheese、シェパードは shepherd（羊飼い）、ハチワレは bee-ware と訳される。名前だけでも動物と分かるように、dog と cat を添える
_DOGS = (("(?:ミニチュア・?)?ダックス(?:フント|フンド)?", "dachshund"), ("(?:ウェルシュ・?)?コーギー", "Corgi"), ("(?:シベリアン・?)?ハスキー犬?(?!な|ボイス|ヴォイス)", "Siberian Husky"), ("パグ犬?", "pug"),
         ("フレンチ・?ブルドッグ", "French bulldog"), ("ボーダー・?コリー", "Border Collie"), ("マルチーズ", "Maltese"), ("シー・?ズー", "Shih Tzu"), ("ダルメシアン", "Dalmatian"),
         ("(?:ジャーマン・?)?シェパード犬?", "German Shepherd"), ("ラブラドール(?:・?レトリー?バー)?", "Labrador Retriever"), ("ゴールデン・?レトリー?バー", "golden retriever"),
         ("トイ・?プードル", "toy poodle"), ("プードル", "poodle"), ("ヨークシャー・?テリア|ヨーキー", "Yorkshire Terrier"), ("サモエド犬?", "Samoyed"), ("ドーベルマン", "Doberman"),
         ("セント・?バーナード", "Saint Bernard"))
_CATS = (("スコティッシュ・?フォールド", "Scottish Fold"), ("マンチカン", "munchkin"), ("アメリカン・?ショートヘアー?|アメショ", "American Shorthair"), ("ロシアン・?ブルー", "Russian Blue"),
         ("ラグドール", "Ragdoll"), ("メイン・?クーン", "Maine Coon"), ("シャム(?=の?猫|の?ネコ)", "Siamese"), ("ベンガル(?=猫|ネコ)", "Bengal"), ("キジトラ", "brown tabby"), ("茶トラ", "orange tabby"),
         ("サバトラ", "gray tabby"), ("ハチワレ", "black and white tuxedo"), ("(?:サビ|さび|錆び?)(?=猫|ネコ)", "tortoiseshell"), ("ノルウェージャン(?:・?フォレスト・?キャット)?", "Norwegian Forest"))
_NAMES = tuple((re.compile(name), proxies, english) for name, proxies, english in (
    # 清水寺は意味の無い綴り、姫路城は Her Royal Highness、通天閣は Prime Minister、札幌は Yokohama と訳される
    ("清水寺", (_CHURCH,), "Kiyomizu-dera temple"), ("浅草寺", (_CHURCH,), "Senso-ji temple"), ("伏見稲荷(?:大社)?", (_CHURCH,), "Fushimi Inari shrine"), ("(?:厳島|嚴島)神社", (_CHURCH,), "Itsukushima shrine"),
    ("雷門", (_GATE,), "Kaminarimon gate with a giant red lantern"), ("通天閣", (_TOWER,), "Tsutenkaku Tower"),
    *((f"{place}城", (_TOWER,), f"{english} Castle") for place, english in (("姫路", "Himeji"), ("名古屋", "Nagoya"), ("熊本", "Kumamoto"), ("松本", "Matsumoto"), ("会津若松", "Aizuwakamatsu"), ("首里", "Shuri"))),
    *((place, _CITIES, english) for place, english in (("札幌", "Sapporo"), ("福岡", "Fukuoka"), ("浅草", "Asakusa"), ("新宿", "Shinjuku"), ("原宿", "Harajuku"), ("池袋", "Ikebukuro"), ("嵐山", "Arashiyama"),
                                                       ("道頓堀", "Dotonbori"), ("秋葉原", "Akihabara"), ("金沢", "Kanazawa"), ("日光(?=の(?:紅葉|東照宮|滝|温泉|街|町))", "Nikko"))),
    ("(?:つらら|ツララ|氷柱)(?!石)", (("ろうそく", "candles?"),), "icicle"), ("三つ編み(?=の)", (("ポニーテール", "ponytails?"),), "braided-hair"),
    ("灯台(?!下)", (_TOWER,), "lighthouse"),  # Night lights と訳される
    *((f"(?:{names})(?!を?(?:する|し|楽し|指|打)|[台場家部])", _GAMES, english) for names, _, english in _PLAYS),
    ("流し(?:そうめん|素麺|ソーメン)", (_NOODLES,), "flowing somen noodles"), ("そうめん|素麺", (_NOODLES,), "somen noodles"), ("焼き芋|焼きいも|やきいも", (_CORN, _SAUSAGE), "roasted sweet potato"),
    ("ステーキ(?=を[^、。]{0,8}焼)", (("肉", "meats?"),), "steak"), ("(?:サンマ|秋刀魚)(?=を[^、。]{0,8}焼|が[^、。]{0,8}焼)", (("魚", "fish"),), "saury fish"),
    ("オーロラ(?=[がをの])", (("虹", "rainbows?"),), "aurora"),  # the lights と訳される
    ("(?:シャボン|しゃぼん)玉", (_BALLOON,), "soap bubble"),
    ("スケボー|スケートボード", (("自転車", "(?:bicycle|bike)s?"),), "skateboard"),
    ("(?<![ァ-ヶー])アイドル(?:歌手)?(?![ァ-ヶー])", (("歌手", "singers?"),), "pop idol singer"),
    # 翻訳モデルは、マントを mantle（暖炉の飾り棚にもなる語）、魔法使いの杖を cane（歩くための杖）と訳す
    ("(?<![ァ-ヶー])マント(?![ァ-ヶー])", (("コート", "coats?"),), "cape"),
    ("魔法の杖|杖(?=[^、。]*(?:魔法使い|魔女|魔導|魔術))|(?<=魔法使いが)杖|(?<=魔女が)杖", (("剣", "swords?"),), "magic staff"),
    # 「街を歩く侍」は lady、「剣を持つ鬼」は spirit になる。文の頭の「侍が」は、そのままで訳せる
    ("(?<=[うくぐすつぬぶむる])(?<!ジャンプしている)(?<!ダンスしている)(?:侍|サムライ)(?![女従医者])", (("武士", "(?:warriors?|samurai)"),), "samurai"),
    ("(?<=[うくぐすつぬぶむるいで])着物(?=(?:の|を着た)(?:女|男|少|子|人|老|娘|侍))", (("スーツ", "suits?"),), "kimono"),  # clothing や dress になる
    ("釣り竿|釣竿|(?<![一-鿿])竿", (("棒", "(?:sticks?|poles?|rods?|bars?)"),), "fishing rod"),
    ("(?<=ピザを)窯|(?<=パンを)窯|(?:ピザ|パン)窯", (("オーブン", "ovens?"),), "brick oven"),
    ("(?<![一-鿿])窯", (("オーブン", "ovens?"),), "pottery kiln"),
    ("(?<=[うくぐすつぬぶむるた])鬼(?![一-鿿ァ-ヶー])", (("悪魔", "(?:demons?|devils?)"),), "oni demon"),
    ("(?<![ァ-ヶー])ソリ|(?:(?<![ぁ-んァ-ヶー])|(?<=[のくたるが]))そり(?=[にでをがは])|橇", (_CARRIAGE,), "sleigh"),
    ("鳥居", (_GATE, ("橋", "bridges?")), "torii gate"), ("こたつ|コタツ|炬燵", (_TABLE,), "kotatsu table"), ("三毛猫", (_CAT,), "calico cat"),
    ("縁側", (_VERANDA,), "wooden veranda"), ("提灯|ちょうちん", (_LAMP,), "paper lantern"), ("灯籠|灯篭", (_LAMP,), "Japanese lantern"),
    ("観覧車", (_MILL,), "Ferris wheel"), ("(?:こい|鯉)のぼり", (_FLAG,), "koi carp streamer"), ("風鈴", (_BELL,), "wind chime"),
    ("かかし|カカシ|案山子", (_DOLL,), "scarecrow"),
    ("田んぼ|田圃", (("牧場", "(?:ranch(?:es)?|farms?)"),), "rice paddy"),
    ("障子", (_WINDOW,), "shoji paper screen"), ("暖簾|のれん", (_CURTAIN,), "noren curtain"), ("座布団", (_CUSHION,), "floor cushion"),
    ("かまくら(?=の中|の前|の横|を作|を|で|に|が|と)", (_TENT,), "snow igloo"), ("門松", (_VASE,), "kadomatsu bamboo decoration"),
    ("(?<!雪)(?:だるま|達磨)(?!さん)", (_DOLL,), "red daruma doll"), ("招き猫", (_DOLL,), "lucky cat figurine"),
    ("けん玉", (_BALL,), "kendama toy"), ("竹(?:とんぼ|トンボ)", (_PLANE,), "bamboo-copter toy"), ("神輿|みこし", (_CARRIAGE,), "portable shrine"),
    ("たこ焼き|たこやき", (_COOKIE,), "takoyaki octopus ball"), ("お好み焼き", (_PIZZA,), "okonomiyaki pancake"), ("焼き鳥", (_SAUSAGE,), "yakitori skewer"),
    ("おにぎり|おむすび", (_SANDWICH,), "onigiri rice ball"), ("天ぷら|天麩羅", (_SANDWICH, _COOKIE), "tempura"), ("餃子", (_COOKIE, _SANDWICH), "gyoza dumpling"),
    ("大福", (_CAKE,), "daifuku mochi"), ("桜餅", (_CAKE,), "sakura mochi"), ("かき氷", (_ICE,), "shaved ice"),
    ("綿あめ|綿飴|わたあめ|綿菓子", (_ICE, _CAKE), "cotton candy"), ("りんご飴", (_ICE, _CAKE), "candy apple"),
    ("焼きそば|焼そば", (_NOODLES,), "yakisoba noodles"), ("牛丼", (_NOODLES,), "beef rice bowl"), ("すき焼き", (_SOUP,), "sukiyaki hot pot"),
    ("抹茶(?!色|アイス|ラテ|ケーキ|味)", (_COFFEE,), "matcha green tea"), ("(?:みかん|ミカン)(?!色|箱)", (_APPLE, _GRAPE), "mandarin orange"), ("急須", (_POT,), "Japanese teapot"), (_ALONE.format("柿"), (_APPLE,), "persimmon"),
    ("銀杏|イチョウ", (_PINE,), "ginkgo"), ("紫陽花|あじさい|アジサイ", (_TULIP, _ROSE), "hydrangea"), ("藤の花", (_TULIP, _ROSE), "wisteria flower"),
    ("彼岸花|曼珠沙華", (_TULIP, _ROSE), "red spider lily"), (_ALONE.format("椿") + "(?:の花)?", (_TULIP, _ROSE), "camellia flower"),
    ("コスモス", (_TULIP, _ROSE), "cosmos flower"), ("すすき|ススキ", (_WHEAT,), "pampas grass"),
    ("(?<![ァ-ヶー])セミ(?![ァ-ヶー])|" + _ALONE.format("蝉"), (_BUTTERFLY, _BEE), "cicada"), ("(?<![ァ-ヶー])トンボ", (_BUTTERFLY, _BEE), "dragonfly"),
    (_ALONE.format("蛍") + "|(?<![ァ-ヶー])ホタル(?![ァ-ヶー])", (_BUTTERFLY, _BEE), "firefly"),
    ("レッサーパンダ", (_PANDA,), "red panda"), ("ラッコ", (_SEAL,), "sea otter"), ("カピバラ", (_SEAL,), "capybara"),
    ("ジンベエザメ|ジンベイザメ", (_SHARK,), "whale shark"), ("シマエナガ", (_SPARROW,), "white long-tailed tit"),
    ("(?<![ァ-ヶー])(?:セキセイ)?インコ(?![ァ-ヶー])", (("小鳥", "(?:(?:little|small) )?birds?"),), "parakeet"), ("(?<![ァ-ヶー])チンチラ(?![ァ-ヶー])", (("ハムスター", "hamsters?"),), "chinchilla"),
    ("河童|カッパ(?=[がはのをと])", (_FROG,), "kappa water creature"), ("天狗", (_DEMON,), "tengu"),
    ("原付|原チャリ", (_SCOOTER,), "moped"), ("人力車", (_CARRIAGE,), "rickshaw"), ("ショベルカー|パワーショベル", (_TRACTOR,), "excavator"),
    ("三味線", (_GUITAR, _PIANO), "shamisen"), ("和?太鼓", (_PIANO, _GUITAR), "taiko drum"), ("尺八", (_FLUTE,), "shakuhachi bamboo flute"), ("(?<![一-鿿])(?:横|縦|竹|草)?笛(?=を吹|の音|を持)", (_FLUTE, _GUITAR), "wooden flute"),
    ("ランドセル", (_BAG,), "Japanese school backpack"), ("セーラー服", (_UNIFORM,), "sailor school uniform"), ("学ラン", (_UNIFORM,), "black school uniform"),
    # 緑のエプロンは green eyebrow、パーカーの少年は Parker's boy、おさげは goodbyes と訳される
    ("割烹着", (_SKIRT, _SWEATER), "white Japanese apron"), ("エプロン(?!ドレス)", (_SKIRT, _SWEATER), "apron"), ("(?<![ァ-ヶー・])パーカー(?![ァ-ヶー]|さん|氏|[君くぐ])", (_SWEATER, ("コート", "coats?")), "hoodie"),
    ("(?<![ァ-ヶー])ベレー帽?(?![ァ-ヶー])", (("帽子", "(?:hats?|caps?)"),), "beret"), ("(?:おさげ|お下げ)髪?(?=の)", (("ポニーテール", "ponytails?"),), "pigtail"), ("甲冑", (_ARMOR,), "samurai armor"), ("手裏剣", (_KNIFE,), "shuriken throwing star"),
    ("扇子", (_UMBRELLA,), "folding fan"), ("うちわ|団扇", (_UMBRELLA,), "round paper fan"), ("番傘|和傘", (_UMBRELLA,), "Japanese paper umbrella"),
    ("下駄", (_SHOE,), "wooden geta sandal"), ("草履", (_SHOE,), "Japanese zori sandal"), ("(?<=[うくぐすつぬぶむる])浴衣(?=の(?:女|男|少|子|人|老|娘))", (("スーツ", "suits?"),), "yukata"), ("浴衣", (_KIMONO,), "yukata"), ("和服", (_KIMONO,), "kimono"),
    ("書道家", (_PAINTER,), "calligrapher"), ("舞妓(?![がは、も]*(?:舞|踊))", (_DANCER,), "maiko geisha"), ("芸者", (_DANCER,), "geisha"), ("力士|お相撲さん", (_WRESTLER,), "sumo wrestler"),
    ("巫女", (_NUN,), "shrine maiden"), ("線香花火", (_FIREWORK,), "sparkler"),
    # 生き物
    ("クワガタ(?:ムシ|虫)?", (_BEETLE,), "stag beetle"), ("ダンゴムシ|だんごむし", (_BEETLE,), "pill bug"), ("ヤモリ", (_LIZARD,), "gecko"),
    ("イノシシ|" + _ALONE.format("猪"), (_BEAR,), "wild boar"), ("(?<![ァ-ヶー])タヌキ|" + _ALONE.format("狸"), (_FOX, _BEAR), "raccoon dog"),
    *((f"(?<![ァ-ヶー・])(?:{names})の{young}", ((young, word),), f"{english} {name}") for breeds, young, word, name in
      ((_DOGS + (("[黒豆赤白]?柴犬?", "Shiba Inu"), ("秋田犬", "Akita")), "子犬", "pupp(?:y|ies)", "puppy"),
       (_CATS + (("三毛猫?", "calico"),), "子猫", "kitt(?:ens?|y|ies)", "kitten")) for names, english in breeds),
    *((f"(?<![ァ-ヶー・])(?:{names})(?![ァ-ヶー])", (_DOG, _FOX), f"{english} dog") for names, english in _DOGS),
    *((f"(?<![ァ-ヶー・])(?:{names})(?:の?(?:猫|ネコ))?(?![ァ-ヶー])", (_CAT, _FOX), f"{english} cat") for names, english in _CATS),
    ("黒柴犬?", (("黒い犬", "black dogs?"), _DOG), "black Shiba Inu dog"), ("柴犬", (_DOG,), "Shiba Inu dog"), ("秋田犬", (_DOG,), "Akita dog"), ("狛犬", (_DOLL,), "stone guardian lion-dog statue"),
    ("(?<![ァ-ヶー])トビ(?=[がはのを])", (_EAGLE,), "black kite bird"), ("(?<![ァ-ヶー])カツオ(?![ァ-ヶー節])", (_TUNA,), "bonito fish"),
    ("(?<![ァ-ヶー])メダカ(?![ァ-ヶー])", (_GOLDFISH,), "medaka fish"), ("錦鯉|" + _ALONE.format("鯉"), (_GOLDFISH,), "koi carp"),
    # 食べ物
    ("(?<![一-鿿])刺身", (_SUSHI,), "sashimi"), ("うどん", (_NOODLES,), "udon noodles"), ("(?:ざる|月見|天ぷら|年越し)(?:そば|蕎麦)|蕎麦(?!畑|屋)|そば(?=をすす|を食べ|をゆで)", (_NOODLES,), "soba noodles"),
    ("オムライス", (_PIZZA,), "omurice omelette"), ("とんかつ|トンカツ", (_SANDWICH,), "tonkatsu pork cutlet"), ("唐揚げ|からあげ", (_COOKIE, _SANDWICH), "fried chicken"),
    ("エビフライ|海老フライ", (_COOKIE, _SANDWICH), "fried shrimp"), ("ハンバーグ", (_PIZZA,), "hamburg steak"), ("おでん", (_SOUP,), "oden stew"),
    ("(?:お)?弁当(?!箱|屋)", (_SANDWICH,), "bento lunch box"), ("どら焼き", (_CAKE,), "dorayaki pancake"), ("たい焼き|鯛焼き", (_COOKIE, _CAKE), "taiyaki fish-shaped cake"),
    ("(?:お)?せんべい|煎餅", (_COOKIE,), "rice cracker"), ("羊羹|ようかん", (_CAKE,), "sweet bean jelly"), ("パフェ", (_ICE,), "parfait"),
    ("(?:いちご|イチゴ|苺)(?!の?(?:ケーキ|ショート|ジャム|ミルク|大福|アイス|パフェ|タルト)|狩り|味|柄|色)", (_APPLE, _GRAPE), "strawberry"), ("枝豆", (_GRAPE,), "edamame"),
    (_ALONE.format("栗") + "(?!の木|色|ごはん|ご飯|きんとん)", (_GRAPE, _APPLE), "chestnut"), ("(?:さつまいも|サツマイモ)(?!畑)", (_CORN,), "sweet potato"),
    # 花
    ("朝顔|アサガオ", (_TULIP, _ROSE), "morning glory flower"), (_ALONE.format("菊") + "(?:の花)?", (_TULIP, _ROSE), "chrysanthemum flower"),
    (_ALONE.format("蓮") + "(?:の花)?|睡蓮(?:の花)?", (_TULIP, _ROSE), "lotus flower"), ("スズラン|すずらん|鈴蘭", (_TULIP, _ROSE), "lily of the valley flower"),
    (_ALONE.format("牡丹") + "(?:の花)?", (_TULIP, _ROSE), "peony flower"), (_ALONE.format("桔梗") + "(?:の花)?", (_TULIP, _ROSE), "bellflower"),
    ("シロツメクサ", (_TULIP, _ROSE), "white clover flower"), ("ネモフィラ", (_TULIP, _ROSE), "nemophila flower"), ("ラベンダー(?!色|の?香)", (_TULIP, _ROSE), "lavender flower"),
    # 場所と景色。「雪原」は Snow White、「水たまり」は pool、「人魚」は seaman と訳される
    ("雪原", (("砂漠", "deserts?"),), "snowy field"), ("(?:水たまり|水溜まり|水溜り)", (("川", "rivers?"), ("池", "ponds?")), "puddle"),
    ("桜並木", (("海岸", "(?:beach(?:es)?|coast|shore)"),), "path lined with cherry trees"), ("紅葉(?=の(?:山|道|森|林))|もみじ(?!狩り)", (("桜", "cherry(?: (?:blossoms?|trees?))?"),), "red autumn leaves"),
    ("屋台(?=[のでがをにはと、。]|$)", (_TENT,), "street food stall"), ("人魚", (_DANCER, _WITCH), "mermaid"), ("目玉焼き", (_PIZZA,), "fried egg"),
    ("虫(?:眼鏡|めがね|メガネ)", (("望遠鏡", "(?:telescopes?|binoculars)"),), "magnifying glass"), ("ブーケ", (_VASE, _DOLL), "bouquet"),
    # そのまま訳すと、サンドバッグは sandbag（土のう）、ラテアートは late art、フリスビーをくわえる犬は円盤の上を走る犬になる
    ("改札口?(?=[をでにのが])", (_GATE,), "ticket gate"), ("毛糸玉|毛糸の玉", (_BALL,), "ball of yarn"), ("砂丘", (("砂漠", "deserts?"),), "sand dunes"), ("(?<![ァ-ヶー])スライム(?=[とがをにはの])", (_DEMON,), "slime monster"),
    ("宇宙船", (("ロケット", "rockets?"),), "spaceship"), ("木漏れ日", (("月の光", "(?:moonlight|moon's light|light of the moon|moon(?= (?:shines?|is shining)))"),), "dappled sunlight through the leaves"),
    ("(?:腕?時計の)?文字盤", (("時計", "(?:clock|watch(?:es)?)"), _LAMP), "watch dial"), ("ライブハウス", (_CHURCH, _LIBRARY), "live music club"), ("ボーカル|ヴォーカル", (("歌手", "singers?"),), "vocalist"),
    ("イヤホン|イヤフォン", (("ヘッドホン", "(?:headphones?|headsets?|earphones?)"),), "earphones"),
    ("サンドバッグ", (_BALL,), "punching bag"), ("ラテアート", (_COFFEE,), "latte art"),
    # 町の物と乗り物
    ("メリーゴー(?:ラ|・ラ|ー・ラ)ンド|回転木馬", (_MILL,), "merry-go-round"), ("ジェットコースター", (_MILL,), "roller coaster"),
    ("(?<![ァ-ヶー軽])トラック(?![ァ-ヶー競]|の荷台)", (_BUS, _TRACTOR), "truck"), ("踏切(?!板)|踏み切り(?=[をでにのが])", (("橋", "bridges?"),), "railroad crossing with barriers"),
    ("露天風呂", (("プール", "(?:swimming )?pools?"),), "open-air hot spring bath"), ("イルカ(?:の)?ショー", (("サーカス", "circus"),), "dolphin show with leaping dolphins"),
    ("自動販売機|自販機", (_SIGN,), "vending machine"), ("銭湯", (_LIBRARY, _CHURCH), "Japanese public bathhouse"), ("シーサー", (_DOLL,), "shisa lion statue"), ("五重塔", (_TOWER,), "five-story pagoda"),
    ("古民家", (_CHURCH, _LIBRARY), "old Japanese wooden house"), ("(?:すべり|滑り)台", (_BENCH,), "playground slide"), ("パラグライダー", (_BALLOON,), "paraglider"),
    ("軽トラ(?:ック)?", (_BUS, _TRACTOR), "small white pickup truck"), ("ダンプカー|ダンプトラック", (_TRACTOR, _BUS), "dump truck"),
    # 人
    ("小学生(?!の?(?:時|頃|ころ))", (("高校生", "high[- ]school(?:ers?| (?:student|kid)s?)"),), "elementary school student"),  # The elementary school（校舎）になる
    ("女忍者|くノ一|くのいち", (_WITCH, _DANCER), "female ninja"), ("お坊さん|坊さん", (_PRIEST,), "Buddhist monk"), ("サラリーマン", (_DOCTOR,), "businessman"),
    ("雪女", (_WITCH,), "ghostly snow woman"),
    # 道具
    (_ALONE.format("硯"), (_FLOWERPOT,), "black inkstone"), ("折り?鶴", (_FLOWERPOT, _DOLL), "origami crane"), ("砂時計", (_LAMP,), "hourglass"),
    ("そろばん|算盤", (_LAMP,), "abacus"), ("ホッチキス|ホチキス", (_LAMP,), "stapler"), ("(?:お)?茶碗", (_DISH,), "rice bowl"),
    ("湯[のみ呑]{1,2}(?=[をがにのはとで、。]|$)", (_MUG,), "Japanese teacup"), ("やかん|ヤカン|薬缶", (_POT,), "kettle"), ("独楽|コマ(?=を回|が回)|こま(?=を回|が回)", (_BALL,), "spinning top"),
    ("オルゴール", (_LAMP,), "music box"), ("(?:豚の)?貯金箱", (_FLOWERPOT,), "piggy bank")))
_NO_PLURAL = re.compile(r"(?:noodles|ice|candy|tea|mochi|grass|armor|tempura|tengu|geisha|samurai|shamisen|yukata|kimono|fish|carp|shrimp|chicken|sashimi|edamame|jelly|sukiyaki hot pot)$")
_MASS = {"ramen", "soup", "wheat", "coffee", "ice cream", "ice-cream", "armor", "armour"}  # 1 つでも a の付かない語

# 動作も、よく知られた動作（ジャンプする）で訳して戻す。「逆立ちする」は stand on her feet、「しっぽを振る」は shake、「羽ばたく」は aching と訳される。
def _whole_names(names):
    """「(?:お)?花見」「虫[取捕]り」を、書き方の一覧にほどく。"""
    names = re.sub(r"[(][?]:([^)|]*)[)][?]([^|]*)", r"\1\2|\2", names)
    names = re.sub(r"[(][?]:([^)|]*)[|]([^)|]*)[)]([^|]*)", r"\1\3|\2\3", names)
    return re.sub(r"([^|]*)\[(.)(.)\]([^|]*)", r"\1\2\4|\1\3\4", names).split("|")


_ACTIONS = tuple((verbs.split("|"), english) for verbs, english in (
    # そのままでは、looks like she's asleep（目をこする）、falls against the wall（もたれる）、boils the water away（振り払う）のような別の場面になる
    ("目をこする|目を擦る", "rub both eyes"), ("膝を抱えて座る|ひざを抱えて座る|膝を抱え込んで座る", "sit hugging both knees"), ("膝を抱える|ひざを抱える", "hug both knees"),
    ("壁にもたれる", "lean against the wall"), ("うなだれる|項垂れる", "hang the head down sadly"),
    ("腰に手を当てる|腰に手をあてる|両手を腰に当てる", "put both hands on the hips"), ("親指を立てる", "give a thumbs up"),
    ("耳をふさぐ|耳を塞ぐ", "cover both ears with the hands"), ("投げキッスをする|投げキッスする|投げキスをする|投げキスする", "blow a kiss"),
    ("水をぶるぶる振り払う|水をぶるぶると振り払う|水を振り払う|体をぶるぶる振る", "shake the water off the body"), ("駆け抜ける", "run at full speed"),
    ("滑り台を滑る|滑り台をすべる|滑り台で遊ぶ", "slide down a playground slide"), ("ボールをくわえて戻ってくる|ボールをくわえて戻る", "carry a ball back in the mouth"),
    ("日傘をさして歩く|日傘を差して歩く", "walk under a parasol"), ("傘をさして歩く|傘を差して歩く", "walk under an open umbrella"),
    ("懐かしそうに写真を見る|懐かしそうに写真を見つめる", "look at an old photo with a gentle smile"),
    *(("|".join(name + verb for name in _whole_names(names) for verb in ("をする", "する", "を楽しむ")), english) for names, english, _ in _PLAYS),
    ("洗濯物を干す|洗濯物をほす", "hang the laundry on a clothesline"), ("布団を干す|ふとんを干す", "hang a futon out to dry"), ("馬に乗る", "ride a horse"), ("ろくろを回す|轆轤を回す", "shape clay on a potter's wheel"), ("将棋を指す", "play shogi"), ("囲碁を打つ", "play the board game Go"), ("相撲を取る|相撲をとる|相撲をする", "wrestle in a sumo match"),
    ("シャボン玉を吹く|しゃぼん玉を吹く|シャボン玉をする|しゃぼん玉をする", "blow soap bubbles"), ("シャボン玉を飛ばす|しゃぼん玉を飛ばす", "blow soap bubbles"),
    ("首をかしげる|首を傾げる", "tilt the head"), ("しゃがむ|しゃがみこむ|しゃがみ込む", "crouch down"), ("寝転ぶ|寝ころぶ|寝そべる", "lie down"), ("逆立ちする|逆立ちをする", "do a handstand"),
    ("コーヒーを淹れる|コーヒーをいれる", "pour coffee into a cup"), ("茶を点てる|お茶を点てる|抹茶を点てる", "whisk green tea in a bowl"),
    ("凧をあげる|凧を揚げる|凧を上げる", "fly a kite"), ("肉を焼く|お肉を焼く", "grill meat"), ("化粧をする|メイクをする", "put on makeup"),
    ("パソコンを打つ|キーボードを打つ|キーボードを叩く", "type on a keyboard"), ("腕を組む", "cross both arms"), ("伸びをする", "stretch the body"), ("泣き崩れる", "collapse in tears"), ("照れる", "blush shyly"), ("落ち込む", "look sad"),
    ("くるくる回る|くるくると回る", "spin around"), ("髪をかき上げる", "brush back the hair"), ("下を向く|うつむく|俯く", "look down"), ("遠くを見つめる", "gaze into the distance"),
    ("なわとびをする|なわとびする", "jump rope"), ("水やりをする|水やりする", "water the plants"), ("傘を差す|傘をさす", "hold an umbrella"), ("手をつなぐ|手を繋ぐ", "hold hands"),
    ("ハイタッチをする|ハイタッチする", "give a high five"), ("乾杯する|乾杯をする", "raise a glass in a toast"),
    ("剣を構える|刀を構える", "hold a sword in a fighting stance"), ("剣を振る|刀を振る|剣を振るう|刀を振るう", "swing a sword"), ("バットを振る", "swing a bat"),
    ("銃を構える", "aim a gun"), ("弓を構える", "draw a bow"), ("槍を構える", "hold a spear ready"), ("暴れる|暴れ回る|暴れまわる", "go on a rampage"),
    ("煙を吐く|煙をはく|煙を吹く", "puff out smoke"), ("煙を上げる|煙をあげる", "puff out smoke"),
    ("弓を引く", "draw a bow"), ("矢を放つ", "shoot an arrow"), ("後ずさりする|後ずさりをする", "step backward"), ("忍び足で歩く", "tiptoe"),
    ("腕立て伏せをする|腕立て伏せする", "do push-ups"), ("太鼓を叩く|太鼓をたたく|和太鼓を叩く", "play the taiko drum"), ("指揮をする", "conduct an orchestra"),
    ("マフラーを巻く", "wrap a scarf around the neck"), ("口紅を塗る", "put on lipstick"), ("考え込む|考えこむ", "think deeply"), ("指をさす|指さす|指を差す", "point a finger"),
    ("敬礼する|敬礼をする", "salute"), ("ピースをする|ピースする|ピースサインをする", "make a peace sign"), ("丸くなって眠る|丸くなって寝る", "sleep curled up"), ("じゃれる|じゃれつく", "play around"),
    ("しっぽを振る|尻尾を振る|シッポを振る", "wag the tail"), ("魚をくわえる", "hold a fish in the mouth"), ("ボールをくわえる", "hold a ball in the mouth"), ("自転車をこぐ|自転車を漕ぐ|自転車に乗る", "ride a bicycle"), ("猫を抱く", "hold a cat in both arms"), ("欠伸をする|欠伸する", "yawn"), ("威嚇する|威嚇をする", "bare the teeth and growl"),
    ("お手をする|お手する", "raise one front paw"), ("水浴びをする|水浴びする", "splash in the water"), ("はしゃぐ", "romp around"), ("舌を出す", "stick out the tongue"), ("骨をかじる", "chew on a bone"),
    ("羽ばたく|はばたく", "flap the wings"), ("枝に止まる|枝にとまる", "perch on a branch"), ("群れで飛ぶ", "fly in a flock"), ("水面をかすめる", "skim the water surface"),
    ("打ち寄せる", "roll in"), ("しおれる|萎れる", "wilt"), ("揺らめく|ゆらめく", "flicker"), ("降り積もる", "pile up"), ("色づく|色付く", "turn red and yellow"),
    ("竹馬に乗る", "walk on tall bamboo stilts"), ("宙返りする|宙返りをする|バク転する|バク転をする", "do a backflip"),
    ("|".join(f"{blade}を{into}{put}" for blade in "刀剣" for into in ("鞘に", "") for put in ("納める", "収める", "おさめる")), "put a sword back into the sheath"),
    ("盾で防ぐ|盾で受け止める", "block with a shield"), ("目を光らせる", "make both eyes glow"),
    ("斬りかかる|斬り掛かる|切りかかる|切り掛かる", "swing a sword"), ("襲いかかる|襲い掛かる", "pounce"),
    ("一礼する|一礼をする|お辞儀をする|お辞儀する|おじぎをする|おじぎする", "bow politely"), ("肩をすくめる", "shrug both shoulders"), ("頭を抱える|頭をかかえる", "hold the head in both hands"),
    ("拳を握る|拳を握りしめる|拳を握り締める", "clench both fists"), ("舌打ちする|舌打ちをする", "click the tongue in annoyance"), ("駄々をこねる|だだをこねる", "throw a tantrum"),
    ("手招きする|手招きをする", "beckon with one hand"), ("背伸びをする|背伸びする|つま先立ちをする|つま先立ちする", "stand on tiptoe"), ("汗をぬぐう|汗を拭う|汗を拭く|汗をふく", "wipe sweat from the forehead"),
    ("指輪をはめる|指輪を嵌める", "put on a ring"), ("赤ちゃんをあやす|赤ん坊をあやす", "rock a baby gently"), ("土下座する|土下座をする", "bow down to the floor on both knees"),
    ("指切りをする|指切りする|指切りげんまんをする", "link little fingers in a promise"), ("頬杖をつく|ほおづえをつく", "rest the chin on one hand"), ("あぐらをかく|胡坐をかく", "sit cross-legged"),
    ("正座する|正座をする", "kneel on the floor"), ("布団をたたむ|布団を畳む", "fold a futon"), ("バイクにまたがる|バイクに跨る|バイクに跨がる", "sit on a motorcycle"), ("ネクタイを締める|ネクタイをしめる", "put on a necktie"),
    ("慰める|なぐさめる", "give comfort with a gentle touch"), ("子供を慰める|子どもを慰める|子供をなぐさめる", "comfort a child"), ("涙をこらえる|涙を堪える", "hold back tears"), ("歯を食いしばる|歯をくいしばる", "grit the teeth"), ("背中合わせに立つ", "stand back to back"), ("すれ違う|すれちがう", "walk past each other"),
    # そのまま訳すと、焚き火をする男は、燃えている男（The man who burns）になる
    ("焚き火をする|たき火をする|焚火をする|たきびをする", "tend a campfire"), ("飛び起きる|とび起きる|跳ね起きる", "sit up suddenly in bed"), ("ホバリングする|ホバリングをする", "hover in the air"),
    ("グラスを傾ける", "sip a drink from a glass"), ("ワイングラスを傾ける", "sip a glass of wine"), ("マシュマロを焼く", "roast marshmallows"), ("スノーボードで滑る|スノボで滑る|スノーボードをする|スノボをする", "ride down the slope on a snowboard"), ("フライパンをあおる|フライパンを煽る|フライパンを振る|鍋を振る|中華鍋を振る", "toss food in a frying pan"),
    ("|".join(ball + dunk for ball in ("", "バスケットボールを", "ボールを") for dunk in ("ダンクする", "ダンクシュートする", "ダンクシュートを決める", "ダンクを決める")), "dunk a basketball"),
    ("観覧車に乗る", "ride a Ferris wheel"), ("木の実をついばむ", "peck at berries"), ("羽化する|羽化をする", "emerge from a cocoon"), ("つまずく|躓く", "stumble"), ("飼い主に甘える", "cuddle up to the owner"), ("フリスビーをくわえる", "hold a frisbee in the mouth"),
    ("遠吠えする|遠吠えをする", "howl"), ("身を乗り出す", "lean forward"), ("いななく", "neigh loudly"), ("お菓子をねだる", "beg for candy"), ("おもちゃをねだる|玩具をねだる", "beg for a toy"), ("おやつをねだる|餌をねだる|エサをねだる|ご飯をねだる", "beg for food"),
    ("髪を編む|三つ編みを編む|三つ編みにする|髪を三つ編みにする|三つ編みをする", "braid long hair"),
    ("|".join(f"ろくろで{ware}を{make}" for ware in ("器", "皿", "茶碗", "壺", "陶器", "湯のみ") for make in ("作る", "つくる")), "shape clay on a pottery wheel"),
    ("木にかんなをかける|木に鉋をかける|板にかんなをかける|板に鉋をかける|かんなをかける|鉋をかける|かんなで木を削る|かんなで板を削る", "shave a wooden board with a hand plane"),
    ("ケーキにクリームを絞る|ケーキに生クリームを絞る|クリームを絞る|生クリームを絞る", "pipe cream onto a cake"), ("ケーキにクリームを塗る|ケーキに生クリームを塗る", "spread cream on a cake"), ("火を吹く|口から火を吹く|火を噴く|口から火を噴く", "breathe fire"),
    ("雪かきをする|雪かきする|雪掻きをする", "shovel snow"), ("聴診器を当てる|聴診器をあてる", "listen to a patient with a stethoscope"),
    ("タクトを振る|指揮棒を振る", "wave a conductor's baton"), ("お地蔵さんに手を合わせる|お地蔵さんに祈る", "pray in front of a small stone statue"),
    ("ガッツポーズをする|ガッツポーズする|ガッツポーズを決める|ガッツポーズを取る|ガッツポーズをとる", "pump one fist in victory"), ("空振りする|空振りをする|空振り三振する", "swing a baseball bat through empty air"),
    ("でんぐり返しをする|でんぐり返しする|でんぐり返りをする|前転する|前転をする", "do a forward roll"),
    ("相合傘で歩く|相合い傘で歩く|相合傘をする|相合い傘をする|相合傘する|相合い傘する", "walk close together under one umbrella"),
    ("手を合わせる", "put both palms together in prayer"),
    ("湧き上がる", "billow up"), ("水しぶきを上げる|水しぶきをあげる", "splash water"), ("急ブレーキをかける", "brake suddenly")))
# (置き換える動作, その訳の原形)。どちらも「する」で終わり、続く形（して、しながら、した）がそのまま使える
_KNOWN_ACTIONS = (("ジャンプ", "jump"), ("ダンス", "dance"))
_ROWS = {"う": "わいっ", "く": "かきい", "ぐ": "がぎい", "す": "さしし", "つ": "たちっ", "ぶ": "ばびん", "む": "まみん", "る": "らりっ"}  # 五段の動詞の、ない・ます・ての前の字
_ICHIDAN = re.compile("[えけげせてねべめれ]る$|傾げる$|構える$")
_IRREGULAR = {"rub": ("rubs", "rubbing", "rubbed"), "hug": ("hugs", "hugging", "hugged"), "shake": ("shakes", "shaking", "shook"), "run": ("runs", "running", "ran"),
              "slide": ("slides", "sliding", "slid"), "carry": ("carries", "carrying", "carried"), "hang": ("hangs", "hanging", "hung"), "dig": ("digs", "digging", "dug"), "throw": ("throws", "throwing", "threw"), "have": ("has", "having", "had"), "hit": ("hits", "hitting", "hit"),
              "ride": ("rides", "riding", "rode"), "write": ("writes", "writing", "wrote"), "catch": ("catches", "catching", "caught"), "take": ("takes", "taking", "took"),
              "toss": ("tosses", "tossing", "tossed"), "sip": ("sips", "sipping", "sipped"),
              "emerge": ("emerges", "emerging", "emerged"), "stand": ("stands", "standing", "stood"), "sit": ("sits", "sitting", "sat"), "kneel": ("kneels", "kneeling", "knelt"), "shrug": ("shrugs", "shrugging", "shrugged"), "beg": ("begs", "begging", "begged"),
              "skip": ("skips", "skipping", "skipped"), "blow": ("blows", "blowing", "blew"), "play": ("plays", "playing", "played"),
              "do": ("does", "doing", "did"), "go": ("goes", "going", "went"), "lie": ("lies", "lying", "lay"), "hold": ("holds", "holding", "held"), "give": ("gives", "giving", "gave"),
              "draw": ("draws", "drawing", "drew"), "swing": ("swings", "swinging", "swung"), "shoot": ("shoots", "shooting", "shot"), "think": ("thinks", "thinking", "thought"),
              "make": ("makes", "making", "made"), "put": ("puts", "putting", "put"), "sleep": ("sleeps", "sleeping", "slept"), "wag": ("wags", "wagging", "wagged"), "stick": ("sticks", "sticking", "stuck"),
              "fly": ("flies", "flying", "flew"), "spin": ("spins", "spinning", "spun"), "step": ("steps", "stepping", "stepped"),
              "flap": ("flaps", "flapping", "flapped"), "wrap": ("wraps", "wrapping", "wrapped"), "skim": ("skims", "skimming", "skimmed"), "tiptoe": ("tiptoes", "tiptoeing", "tiptoed")}


def _forms(verb):
    """動詞の形と、「する」の同じ形の組。「剣を構えた侍」は、構えたままの姿なので「している」にする。"""
    if verb.endswith("する") and not verb.endswith("こする"):
        return ((verb, "する"), (verb[:-2] + "した", "している"), (verb[:-2] + "し", "し"))
    stem, end = verb[:-1], verb[-1]
    if _ICHIDAN.search(verb):
        return ((verb, "する"), *((stem + tail, "し" + tail) for tail in ("て", "な", "ま", "、")), (stem + "た", "している"))
    _, polite, joined = _ROWS[end]
    voiced = end in "ぐぶむ"
    return ((verb, "する"), (stem + joined + ("で" if voiced else "て"), "して"), (stem + joined + ("だ" if voiced else "た"), "している"),
            *((stem + polite + tail, "し" + tail) for tail in ("ま", "な", "、")))


# 「赤い傘を差す」は、傘に付く語が宙に浮くので読まない。動作の前が、主語か場所の切れ目のときだけにする
_ACTION_BEFORE = "(?:(?<=[がはもてでに、。])|(?<=[一-鿿々]と)|(?<=ながら)|(?<=から)|(?<=大きく)|(?<=ゆっくり)|(?<=ゆっくりと)|(?<=力強く)|(?<=激しく)|(?<=静かに)|^)"
# 「馬に乗って駆ける」は、そのままで running on a horse と訳せる
_ACTION_AFTER = "(?!よう|みたい|先|友|仲間|二人|ふたり|[2２]人$)(?:(?<=竹馬に乗って)|(?<!馬に乗って(?!い)))"
_ACTION_FORMS = tuple((form, known, english) for verbs, english in _ACTIONS for verb in verbs for form, known in _forms(verb))


def _actions_in(text):
    """指示にある動作の (日本語の形、置き換える形、英語、探す式)。"""
    # 500 を超える形を全部正規表現で探すと、長い指示で 2 秒かかる
    return [(form, known, english, name) for form, known, english in _ACTION_FORMS if form in text
            for name in (re.compile(_ACTION_BEFORE + re.escape(form) + _ACTION_AFTER),) if name.search(text)]


def actions_in_english(text):
    """指示にある動作の英語（giving a paw）。日本語を読めるモデルにも、動作の名前だけは英語で添える。"""
    return list(dict.fromkeys(_conjugated(english, "ing") for _, _, english, _ in _actions_in(text)))


# 「きれいな絵」のモデルは日本語を読めるが、「スイカ」で瓜、「けん玉」で木刀、「門松」で松の木を描く。英語の名前を添えると、その物を描く。
# ここに書くのは、翻訳モデルは正しく訳すか、訳す名前だけでは形が伝わらない物。ほかの名前は _NAMES の英語を使う
_WHOLE = "(?<![ァ-ヶー]){}(?![ァ-ヶー])"
_PICTURED = tuple((re.compile(name), english) for name, english in (
    ("流し(?:そうめん|素麺|ソーメン)", "somen noodles flowing in water down a split bamboo pipe"),
    ("高速道路", "multi-lane expressway with guardrails"),
    ("こたつ|コタツ|炬燵", "kotatsu, low table covered with a quilt"), ("門松", "kadomatsu, New Year decoration of cut bamboo and pine"), ("けん玉", "kendama, wooden cup-and-ball toy"),
    ("ランドセル", "boxy leather Japanese school satchel"), ("かかし|案山子", "scarecrow"), ("獅子舞", "Japanese shishimai, red lacquered wooden lion mask with green cloth body"), ("雪だるま", "snowman"), ("鏡餅", "two stacked round mochi with an orange on top"),
    ("(?:ひな|雛)人形", "hina dolls on red tiers"), ("てるてる坊主", "white cloth ghost doll hanging at the window"), ("紙飛行機", "paper airplane"), ("紙風船", "Japanese paper balloon"),
    ("スイカ(?!割り)|西瓜(?!割り)", "watermelon"), (_WHOLE.format("メロン"), "melon"), ("パイナップル", "pineapple"), ("(?<!山)(?:ぶどう|ブドウ|葡萄)", "grapes"), ("さくらんぼ|サクランボ", "cherries"),
    (_WHOLE.format("ナス") + "|茄子", "eggplant"), ("かぼちゃ|カボチャ|南瓜", "pumpkin"), ("大根", "daikon radish"), ("きゅうり|キュウリ|胡瓜", "cucumber"), ("とうもろこし|トウモロコシ", "corn on the cob"),
    ("(?:たけのこ|タケノコ|筍)", "bamboo shoot"), ("ハリネズミ", "hedgehog"), (_WHOLE.format("リス"), "squirrel"), ("モモンガ", "flying squirrel"), ("カワウソ", "otter"), ("フクロウ|梟", "owl"),
    (_WHOLE.format("コウモリ"), "bat animal"), ("クジャク|孔雀", "peacock"), (_WHOLE.format("ツバメ") + "|燕", "swallow bird"), (_WHOLE.format("カラス") + "|烏(?!龍|賊)", "crow"),
    (_WHOLE.format("クラゲ") + "|海月", "jellyfish"), (_WHOLE.format("タコ") + "|蛸", "octopus"), (_WHOLE.format("カニ") + "|蟹", "crab"), ("アルパカ", "alpaca"), ("シマウマ", "zebra"), (_WHOLE.format("ワニ"), "crocodile"),
    ("(?<!風)(?<!の)気球", "hot air balloon"), ("潜水艦", "submarine"), ("消防車", "fire truck"), ("救急車", "ambulance"), ("新幹線", "Shinkansen bullet train"), ("蒸気機関車", "steam locomotive")))


def things_in_english(text):
    """指示にある、日本語だけでは違う物が描かれる名前の英語（watermelon）。"""
    found = {}
    for name, english in (*_PICTURED, *((name, english) for name, _, english in _NAMES)):
        if (match := name.search(text)) and not any(start < match.end() and match.start() < end for start, end in found):
            found[match.span()] = english
    return list(dict.fromkeys(english for _, english in sorted(found.items())))


def _conjugated(english, form):
    """英語の動作を、置き換えた動作の英文での形（s、ing、ed。無ければ原形）に合わせる。"""
    def one(verb):
        if form == "":
            return verb
        place = ("s", "ing", "ed").index(form)
        if verb in _IRREGULAR:
            return _IRREGULAR[verb][place]
        if form == "s":
            return verb + ("es" if re.search("(?:sh|ch|ss|x)$", verb) else "s")
        return (verb[:-1] if verb.endswith("e") else verb) + form
    head, _, rest = english.partition(" ")
    rest = re.sub("(?<=and )growl", lambda match: one(match[0]), rest)
    return (one(head) + " " + rest).strip()


_DESCRIBED = re.compile(r"\b(?:big|large|huge|small|little|hot|cold|red|white|black|green|blue|yellow|delicious|sweet|old|new|one|two|three) $", re.I)  # 間に a は入らない


# 翻訳モデルが取り違える言い回しと、同じ場面のまま正しく訳せる言い回し。「髪をなびかせて走る」は、髪を snub（冷たくあしらう）と訳される。
# 昔話と歴史の人。桃太郎は Momoro、赤ずきんは Red trees、牛若丸は Young cows、織田信長は The manager of the castle と訳される。
# 絵のモデルも名前では姿を思い出せないので、見た目で言う。(名前, 姿)
_LORD = ("(?:織田)?信長|(?:豊臣|羽柴)?秀吉|(?:徳川)?家康|(?:伊達)?政宗|(?:真田)?幸村|(?:上杉)?謙信|(?:武田)?信玄|(?:明智)?光秀")
_TALE_PEOPLE = (
    ("桃太郎|ももたろう", "侍の服を着た少年"), ("浦島太郎|うらしまたろう", "若い漁師"), ("金太郎|きんたろう", "赤いエプロンの男の子"), ("一寸法師|いっすんぼうし", "小さな侍"),
    ("牛若丸|(?:源)?義経", "若い侍"), ("(?:武蔵坊)?弁慶", "大きな僧侶"), ("赤ずきん|あかずきん|赤頭巾", "赤いフードの少女"), ("かぐや姫|かぐやひめ|乙姫|織姫", "着物を着た美しい姫"),
    ("彦星", "着物を着た若い男性"), ("紫式部|清少納言|小野小町", "着物を着た長い黒髪の女性"), ("卑弥呼", "白い服を着た古代の女王"), ("聖徳太子", "着物を着た王子"), ("三蔵法師", "僧侶"),
    (_LORD, "鎧を着た侍"), ("(?:宮本)?武蔵", "二本の刀を持った侍"), ("(?:坂本)?[龍竜]馬", "着物を着た侍"), ("新[選撰]組", "青い上着を着た三人の侍"),
    ("座敷(?:わらし|童子?)", "着物を着た小さな女の子"), ("なまはげ", "藁の服を着た赤い鬼"))
TALE_PEOPLE = "|".join(name for name, _ in _TALE_PEOPLE)
_EASIER = tuple((re.compile(said), easier) for said, easier in (
    *((rf"(?<![一-鿿])(?:{name})(?:ちゃん|さん|さま|様|公(?!園))?(?![一-鿿]|の(?:絵本|お?話|物語|本|歌|動画|アニメ))", looks)
      for name, looks in ((rf"(?:{_LORD})(?:と|、)(?:{_LORD})", "鎧を着た二人の侍"), *_TALE_PEOPLE, ("竜宮城", "海の底の美しい城"))),
    # 幻想的な森は Imagination forest、切ない表情は uncut face、ほのぼのした日常は gloomy、のどかな村は thirsty と訳される
    ("幻想的な(?=[一-鿿ァ-ヶーA-Za-z])", "夢のような"), ("(?<!大)切な(?=[いくげそさ])", "悲し"), ("のどか(?=[なでに])", "穏やか"),
    ("ほのぼのと?した(?=村|町|街|里|田舎|集落|商店街|風景|景色|光景)", "あたたかい雰囲気の"), ("ほのぼの(?:と)?した", "心温まる"),
    ("鎧の(?=騎士|戦士|兵|侍|武者|勇者|王|敵|巨人|[男女少人])", "鎧を着た"),  # 赤い鎧の敵は、鎧の敵（The enemy of the red armor）になる
    ("ベレー帽の(?=[男女少子老青画娘人])", "ベレー帽をかぶった"),
    # moon shines、raining hard、The sunset sets、Stars flow、going to take a rainbow になる
    ("夕[日陽]が沈む", "太陽が沈む"), ("壁にもたれかかる(?=$|[、。])", "壁にもたれる"), ("夜空に星が流れる", "流れ星が夜空を飛ぶ"), ("風が(.{0,8}?)駆け抜ける", r"風が\1吹く"), ("(?<!流れ)星が流れる", "流れ星が空を飛ぶ"), ("流れ星が流れる", "流れ星が空を飛ぶ"),
    ("(?:驚いて|びっくりして)飛び上がる", "驚いてジャンプする"),
    ("頷(?=[くいきかけ])", "うなず"),  # 漢字のままだと gets sick になる
    # 会社員は The company、白いワンピースは white-piece、洋館は ocean museum と訳される
    ("(?:女性|女の|若い女性の)会社員|会社員の女性|(?<![A-Za-z])OL(?![A-Za-z])", "スーツ姿の女性"), ("会社員の男性|男性(?:の)?会社員", "サラリーマン"),
    ("(?<!元)会社員(?=[がはをにの、])", "サラリーマン"), ("ワンピース(?=の|を(?:着|身|まと)|姿|が)", "ドレス"), ("洋館", "西洋の屋敷"),
    ("雪山の(?=頂|山頂|てっぺん)", "雪に覆われた山の"), ("雪山(?=[をに]登)", "雪の山"), ("モデルの女性", "女性モデル"), ("農家の(?:おじさん|人)", "農夫"), ("農家の男性", "男性の農家"), ("(肉|ステーキ)を鉄板で焼", r"熱い鉄板の上で\1を焼"),
    ("ビールをジョッキに", "ビールをマグに"), ("ジョッキのビール", "ビールのマグカップ"), ("誓いのキス", "キス"), ("七輪(?=で)", "炭火"), ("回し車(?:を|の中を)(?=走|回)", "回転する車輪の中を"),
    # 練習・発表・揺られるなどは、映る動きそのものに直す。そのままでは「practice boys」「a woman who presents herself」になる
    ("(?<=[うくぐすつぬぶむる])練習を(?=する|し(?:て|た))", "練習"), ("(?<=[うくぐすつぬぶむる])練習(?:する|し(?:ている|てる|た))(?=$|[^一-鿿ぁ-ん])", ""),
    ("(?<=[うくぐすつぬぶむる])練習(?:する|し(?:ている|てる|た))(?=[一-鿿])", ""),
    ("を肩車(?:する|し(?:ている|てる|た))", "を肩に乗せて歩く"), ("を肩車して(?=[^、。]{0,6}歩)", "を肩に乗せて"),
    ("(?<=飼い主)に飛びつ(?:く|いて(?:く|いく)る?)", "に向かってジャンプする"),
    ("ホームランを打つ", "バットでボールを遠くへ打つ"), ("ホームランを打っ", "バットでボールを遠くへ打っ"), ("(?:プレゼン|プレゼンテーション)(?=する|し(?:て|た))", "プレゼンを"),
    ("(?<=電車|列車)に揺られ(?:る|ている|てる)", "に乗っている"), ("(?<=電車|列車)に揺られ(?:て|ながら)", "に乗って"),
    ("(?:雷|雷鳴)が(?:鳴る|轟く|とどろく|鳴り響く)(?=[^、。]{0,3}(?:夜|街|町|空|海|森|山|丘|城|荒野|草原))", "稲妻が光る"),
    ("(?<=猫が)(こたつで|日なたで|ひなたで|箱の中で|膝の上で|ソファで|ソファの上で|ベッドで|ベッドの上で)?丸くなる", lambda m: (m[1] or "") + "丸くなって眠る"),
    ("(?<=クジラが|くじらが)(?:潮を(?:吹く|噴く|吹き上げる|噴き上げる))|(?<=鯨が)(?:潮を(?:吹く|噴く|吹き上げる|噴き上げる))", "背中から水を吹き上げる"),
    ("屋根を飛び移", "屋根から屋根へ飛び移"), ("峠道?(?=を|の|で)", "山道"), ("(?<!ガラスの)水槽(?:の中)?を(?=泳)", "ガラスの水槽の中を"), ("^友達が(?=乾杯|バーベキュー)", "友達同士が"),
    ("(銃|槍)を構えて(?=[^、。]{0,6}(?:進|歩|走|駆け|突進|突撃))", r"\1を持って"),
    ("(?:剣|刀)を構えて(?=[^、。]{0,6}(?:進|歩|走|駆け|突進|突撃))", "剣を持って"),
    ("(?:風に)?髪を(?:風に)?なびかせ[るた]", "髪が風に揺れる"), ("(?<!に)髪をなびかせ", "髪を風になびかせ"), ("(?<=頭を)なで", "撫で"), ("(?<![一-鿿])月夜に", "月明かりの夜に"), ("前足を上げていななく", "後ろ足で立ち上がる"), ("花冠をかぶ", "花の冠をかぶ"),
    ("マントが(?:風に)?なび(?:く|(い)(?=て|た)|(き))", lambda m: "マントが風に揺れ" + ("" if m[1] or m[2] else "る")), ("マントを(?:風に)?なびかせ[るた]", "マントが風に揺れる"), ("マントを(?:風に)?なびかせ(?:て|ながら)", "マントを着て"), ("旗がなびく", "旗が風に揺れる"),
    ("(?<=山[へに])[芝柴]刈りに", "薪を拾いに"),  # 桃太郎の芝刈りは、庭の芝を刈ること（mow lawns）ではない
    # 動画の題名によくある語。ルーティンは Lutin、ホラーは Oh, wow になる
    ("(?<=朝の)(?:モーニング)?ルー?ティー?ン|(?<=夜の)(?:ナイト)?ルー?ティー?ン", "時間"), ("(?:^|(?<=[、。]))ホラー(?=$|[、。])", "不気味な雰囲気"),
    ("^(?P<x>(?!.*(?:バスケ|ハンドボール))[^。]*)ドリブル(?:しながら|して)走", r"\g<x>ボールを蹴りながら走"), ("^(?P<x>(?!.*(?:バスケ|ハンドボール))[^。]*)ドリブル(?P<y>する|し(?=[てた]))", lambda m: m["x"] + "ボールを蹴りながら走" + ("る" if m["y"] == "する" else "っ")),
    ("ゴールが決ま(る|って|った)", lambda m: "ボールがゴールに入" + m[1]),
    ("斬り合(う|って|った)", lambda m: "刀で戦" + m[1]), ("斬り合い", "刀での戦い"), ("(?<=剣士が)打ち合", "竹刀で戦"),
    ("(?P<x>箱|穴|袋|かご|籠|段ボール)から顔を(?:出す|のぞかせる|覗かせる)", r"\g<x>の中から外を見る"), ("(?:^|(?<=[、。]))ホーム(?=[でにの])", "駅のホーム"),
    ("(?:パソコン|PC|ＰＣ)に向か(?:って(?:いる|る)|う)", "パソコンを使っている"), ("観客が(?:沸く|沸いて(?:いる|る)|わく)", "観客が歓声を上げる"), ("シュートを(?:打つ|放つ|する)", "ボールをゴールに向かって蹴る"),
    ("(?<!ゴール)キーパーが(?:飛びつ|跳びつ|横っ飛び)", "ゴールキーパーがボールに飛びつ"), ("洞窟を見つけて避難", "洞窟を見つけて中に入"),
    ("うちの(?:猫|犬|ネコ|イヌ|子)(?:みたい|のよう)な(?=[^、。]*[猫犬])", ""), ("空撮(?:みたいな|のような|っぽい)(?:感じ|映像|動画)?(?:で)?(?=$|[、。])", "上空からの眺め"),
    ("目覚ましを(?=止め|とめ)", "目覚まし時計を"), ("うとうと(?:する|して(?:いる|る))", "居眠りする"), ("負けそうにな(?=る|って)", "追い詰められ"), ("必殺技で勝つ", "光線で敵を倒す"), ("(?P<x>[^、。がは]{1,10})が(?P<y>[^、。がは]{1,10})と餅つきを", r"\g<x>と\g<y>が餅つきを"), ("^夜景(?=$|[、。])", "夜の街の明かり"),
    ("電車に間に合う", "急いで電車に乗る"),
    ("(?:構図|アングル|カメラ)は(?:真上|上|俯瞰|空撮)(?:から)?(?=$|[、。])", "上空からの眺め"), ("(?:構図|アングル|カメラ)は(?:正面|真正面)から(?=$|[、。])", "正面からの眺め"), ("(?:構図|アングル|カメラ)は(?:横|真横)から(?=$|[、。])", "横からの眺め"),
    ("ご飯にカレーをかけ|カレーをご飯にかけ", "カレーソースを白いご飯の上にかけ"), ("カメがゴールす(?=る)", "カメがゴールラインを越え"), ("(?:ボールが)(?:バスケットの)?(?:リング|ネット)に入", "ボールがバスケットのゴールに入"),
    ("おそるおそる(?:雪に)?触(?=[っる])", "そっと触"), ("朝になると人間に戻", "朝に人間の姿に戻"), ("トナカイの(?=ソリ|そり|橇)", "トナカイの引く"), ("朝焼けの海", "オレンジ色に染まる海"), ("お菓子の家", "クッキーでできた家"), ("ペンライトを", "光る棒を"),
    ("ハイハイ(?:で|しながら|して)(?:近[づず]い|寄っ|やっ)て(?=く|来|き)", "這って"), ("(?<!の)素振りをす(?=る)", "バットを振"), ("(?<!の)素振りをして", "バットを振って"), ("ツーリングする", "走る"), ("くるっと回る", "くるりと一回転する"), ("くるっと回って", "くるりと一回転して"),
    ("フランベで炎が(?:バー[ッっ]?[とて]?)?上が", "フライパンから大きな炎が上が"), ("髪を垂ら(?=[すし])", "長い髪を下ろ"), ("髪(?:を|に)登(?=[るっ])", "長い髪につかまって塔を登"),
    # 紹介の動画でよく映る物。女将は general（将軍）、板前は board、外観は appearance（人の見た目）になる
    ("^([^。、カメラ]{0,12}[^。、ぁ-ん])の(?:動画|ムービー)$", r"\1"),  # 猫の動画は Cat video（画面に映る動画）になる
    ("笑顔の女将", "着物を着て笑う女性"), ("女将(?:さん)?(?!軍)", "着物の女性"), ("板前(?:さん)?(?=[^、。]{0,8}(?:寿司|鮨))", "寿司職人"), ("板前(?:さん)?", "料理人"),
    ("接客(?=する|し[てた])", "お客さんと話"), ("(?<=お客さんと話)(する|し(?=て))", lambda m: "す" if m[1] == "する" else "し"),
    ("(?<=の)外観", "外側"), ("^外観", "建物の外側"), ("店内の(?:様子|雰囲気)|^店内(?=$|[、。])", "店の中"), ("スクランブル交差点", "大きな交差点"),
    # 駅員は station、バッターは grasshopper（バッタ）、もたれかかるは falls in love になる
    ("駅員(?:さん)?", "駅の係員"), ("(?<![ァ-ヶー])バッター(?![ァ-ヶー])", "野球選手"), ("(?<=男性|女性|彼氏|彼女|恋人|少年|少女|父親|母親)に(?:もた|凭)れ(?:かか|掛か)", "の肩に寄りかか"),
    ("相合い?傘で歩く(?=[一-鿿])", "一本の傘をさして歩く"), ("(?<=筆で)字(?=を)", "文字"), ("(?<=矢が)的に(?:刺さ|突き刺さ|ささ)(る|(っ)(?=て|た))", lambda m: "的の真ん中に当た" + m[1]),
    ("髪を三つ編みにした|三つ編みにした髪の|三つ編みの髪の|三つ編み姿の|三つ編みをした", "三つ編みの"),
    # 「雨が上がる」は going to rain、「雨上がり」は raining と、逆に訳される
    ("(?<=雨)が(?:上が|あが)(?:る|(っ)(?=て|た)|(り))", lambda m: "が止" + ("ん" if m[1] else "み" if m[2] else "む")), ("(?<=が止ん)て(?:いる|る)(?=[一-鿿])", "だ"), ("(?<=が止ん)て", "で"), ("(?<=が止ん)た", "だ"),
    ("雨(?:上がり|あがり)の(?=[^、。の]{1,4}[にをで])", "雨が止んだ"), ("雨(?:上がり|あがり)の", "雨が止んだ後の"), ("雨(?:上がり|あがり)(?=に)", "雨が止んだ後"),
    # 「猫をなでる」は、なめる・着る・キスするになる。頭を撫でる、なら伝わる
    ("(猫|ネコ|ねこ|犬|イヌ|いぬ|馬|ウマ|牛|羊|ヤギ|うさぎ|ウサギ|兎|パンダ|クマ|熊|虎|トラ|ライオン|狼|オオカミ|イルカ|象|ゾウ|鹿|シカ|ハムスター|ドラゴン|竜|恐竜|子供|子ども|こども|赤ちゃん|孫|息子|娘|少年|少女|男の子|女の子)を((?:優しく|やさしく|そっと|ゆっくり(?:と)?)?)(?:なで|撫で)", r"\1の頭を\2撫で"),
    ("(?<![小な])旗を立てて(?=、?(?:手で)?敬礼)", "旗の横に立って"), ("風で((?:[^、。がをで]{1,6}の)?髪)が(?=なび)", r"\1が風に"), ("(?<=光が)差す", "差し込む"),
    ("(?<=尻尾を振)って(?:駆け寄る|駆け寄ってくる)", "りながら走ってくる"), ("(?<=しっぽを振)って(?:駆け寄る|駆け寄ってくる)", "りながら走ってくる"),
    ("(?<=広げて)(?:くるくる(?:と)?)?回る", "回転する"),
    ("(?<=茶を|汁を)すする", "飲む"), ("(?<=茶を|汁を)すすって", "飲んで"), ("(?<=茶を|汁を)すすった", "飲んだ"), ("(?<=茶を|汁を)すすり", "飲み"),
    (r"((?:ラーメン|うどん|そば|蕎麦|そうめん|パスタ|麺)を)(?:ズルズル|ずるずる)?(?:と)?すする", r"\1食べる"),
    (r"((?:ラーメン|うどん|そば|蕎麦|そうめん|パスタ|麺)を)(?:ズルズル|ずるずる)?(?:と)?すす(?:っ(?=て|た)|り)", r"\1食べ"), ("競り(?!合|上|負|勝)", "オークション"),
    ("日が差し込(?=む|み|ん)", "日の光が差し込"), ("(?<=竿が)(?:大きく)?しなる", "曲がる"), ("(?<=竿が)(?:大きく)?しなって", "曲がって"), ("浴衣の(?=(?:二|ふた|三)人)", "浴衣を着た"), ("正座した(?=[^、。]{0,8}(?:が|は|の))", "床に座った"),
    (r"(?<=[をに])抱き上げ|(?<=[をに])抱きあげ", "両腕で持ち上げ"), ("(スマホ|スマートフォン|携帯)をいじる", r"\1を使う"), ("(スマホ|スマートフォン|携帯)をいじ(っ|り)", lambda m: m[1] + "を使" + {"っ": "っ", "り": "い"}[m[2]]),
    ("(?<=歩く)恋人(?:たち|同士)?|(?<=つなぐ)恋人(?:たち|同士)?", "カップル"), ("すれ違う(?=(?:二|ふた|2|２)(?:人|り)(?:$|の))", "通りで通り過ぎる"),
    ("((?:マグロ|鮪|魚|ブリ|カツオ|鮭)を)解体(?:する|し(?=て|た))", lambda m: m[1] + ("切る" if m[0].endswith("る") else "切っ")), ("(?<=を切る)職人", "料理人"),
    ("飛び移(?:る|(っ)(?=て|た)|り)", lambda m: "ジャンプ" + ("する" if m[0].endswith("る") else "し")), ("(?<=カーテン)に隠れ|(?<=カーテンの中)に隠れ", "の後ろに隠れ"),
    ("(?:ほうき|箒|ホウキ)で(?=[^、。]{0,4}飛)", "箒に乗って"), ("(?<=[うくぐすつぬぶむる])((?:女性|男性|少女|少年|ピアニスト|職人|料理人|シェフ|人)の)手元$", r"\1手"),
    (r"(雪山|斜面|ゲレンデ|坂道?)を((?:スノーボード|スノボ)で滑)", r"\1で\2"),
    ("(?:頬張|ほおば|頬ば)(る|(っ)(?=て|た)|り)", lambda m: "食べ" + ("る" if m[1] == "る" else "")), ("チーズが(?:びよーん|ビヨーン|とろーり|トローリ)?(?:と)?伸びる(?=ピザ|トースト|ハンバーグ|グラタン)", "溶けたチーズの"),
    (r"(?<![一-鿿とのや])(子猫|子犬|猫|犬)が(?=じゃれ(?:合|あ))", r"二匹の\1が"), ("じゃれ(?:合|あ)いながら", "遊びながら"), ("じゃれ(?:合|あ)(?:う|(って)|(い))", lambda m: "一緒に遊" + ("んで" if m[1] else "び" if m[2] else "ぶ")), ("(?<=[がは])涙を流す$", "静かに泣く"), ("走り出(?:す|(し)(?=て|た))", lambda m: "走り始め" + ("" if m[1] else "る")), ("(ろうそく|ロウソク|キャンドル)の[火炎]が揺れ(?:る|(て))", lambda m: m[1] + "の炎が揺らめ" + ("いて" if m[2] else "く")), ("(?<=雨が)(窓(?:ガラス)?)を伝(?:う|(っ)(?=て|た))", lambda m: m[1] + "を流れ落ち" + ("" if m[2] else "る")),
    ("朝(?:もや|靄)", "朝霧"), ("夕立(?=のあと|の後|が(?:やん|止ん|上が|あが))", "雨"), ("稲穂(?=が|の)", "稲"), ("(?<=古い)町並み(?=を|の中を)", "町"),
    ("滑走路を(?=離陸)", "滑走路から"), ("(?:スケート(?:リンク|場)|アイスリンク)で(?=[^、。]{0,8}転)", "氷の上で"),
    ("(?:町|街)を踏み(?:つぶ|潰)(す|し)", lambda m: "街を壊" + m[1]), (r"(ロケットが(?:[^、。]{0,6}?空[にへ])?)(?:(?:炎|火|煙)を(?:吹|噴|吐)(?:いて|きながら))?打ち上が(?:る|っ(て|た))",
     lambda m: m[1] + ("" if m[1][-1] in "にへ" else "空へ") + {"て": "飛んで", "た": "飛んだ"}.get(m[2], "飛ぶ")),
    ("ギタリスト(?=が[^、。]{0,8}ギター)", "音楽家"), ("パティシエ", "菓子職人"), ("(?<=ホットケーキ)に垂ら|(?<=パンケーキ)に垂ら", "にかけ"),
    ("すれ違いざまに(?=斬|切)", "剣を振って"), ("雪まみれになる", "雪で白くなる"),
    ("(?<=パソコン)に向かって(?=[^、。]{0,4}(?:仕事|作業|勉強))", "で"),
    ("ミニマルな", "シンプルな"), ("ホラーの(?=館|家|屋敷|病院|学校|村|街)", "怖い"), ("キュートな", "かわいい"), ("近未来の(?!街|都)", "未来の"),
    # 場面の題名だけの書き方。そのままでは met、propose、a date になり、映る物が無い
    *((f"(?:^|(?<=[、。])){said}(?=$|[、。])", shown) for said, shown in (
        ("(?:二人の)?デート", "カップルが一緒に街を歩く"), ("(?:二人の)?出会い", "若い男女が出会う"), ("プロポーズ", "男性が女性に指輪を渡す"), ("告白", "男性が女性に花束を渡す"),
        ("(?:二人の)?再会", "二人が抱き合う"), ("(?:二人の)?別れ", "二人が手を振る"), ("ケーキ入刀", "新郎新婦がケーキを切る"), ("(?:赤ちゃんの)?(?:誕生|出産)", "生まれたばかりの赤ちゃん"),
        ("乾杯", "人々がグラスで乾杯する"), ("走る足元", "走る人の足"))),
    ("赤ちゃんが(?:生|産)まれ(?:る|た|て)?(?=$|[、。])", "生まれたばかりの赤ちゃんが眠る"), ("(?<=地球)を飛び立", "から飛び立"), ("(?<=寺で)着物の(?=女|男|少)", "着物を着た"),
    ("七五三の(?=子|女|男|少|娘|兄|姉)", "着物を着た"),
    ("疾走する", "速く走る"), ("疾走し(?=て|た)", "速く走っ"), ("疾走し", "速く走り"),
    ("火花(?=が散)", "スパーク"), ("魔法陣|魔方陣", "魔法の円"), ("花火が打ち上が", "花火が上が"), ("夕日が沈む(?=海|湖|水平線|地平線)", "太陽が沈む"),
    ("ゴールを決める", "ゴールに向かってボールを蹴る"), ("ゴールを決めた", "ゴールに向かってボールを蹴った"), ("ギターをかき鳴らす", "ギターを弾く"), ("ギターをかき鳴らし(?=て|た)", "ギターを弾い"), ("ギターをかき鳴らし", "ギターを弾き")))


_MANY = re.compile(r"(?:\b(?:they|these|those|geese|mice|sheep|people|men|women|children|police|fish|birds|two|three|both|many|some)\b|\b(?!(?:this|lens|gas|canvas)$)[a-z]*[^su']s$| and )", re.I)
# 「going to」のあとが場所なら、これからすることではなく、行く先（going to the castle、going to school）
_PLACE_AHEAD = (r"(?:the|an?|his|her|their|its|my|your|our|this|that|these|those|some|another|one|school|work|bed|church|town|class|college|university|war|sea|space|heaven|hell|court|market|hospital|prison|jail|kindergarten|"
                r"temples?|shrines?|parties|festivals?|concerts?|schools|downtown|home|outer|high|elementary|junior|middle|night|old|big|small|new|different)")
_WILL = re.compile(rf"\b(?:will|(?:is|are) going to(?! {_PLACE_AHEAD}\b)) (?!not\b|have been\b)" r"((?:(?!(?:fly|rely|apply|reply|supply) )[a-z]+ly |now |soon |then |always |never |also |just |still |all |both |even |often |almost |first |finally |once |again )?)([a-z]+)(?: and ([a-z]+))?\b")


def _third(verb):
    return ("has" if verb == "have" else verb[:-1] + "ies" if re.search("[^aeiou]y$", verb)
            else verb + "es" if re.search("(?:sh|ch|s|x|z|o)$", verb) else verb + "s")


def happening_now(english):
    """「車が爆発する」の訳 The car will explode を、The car explodes にする。これから起きることに読めると、起きる前の絵になる。"""
    def one(found):
        before = re.split(r"[,.;:!?]\s*", english[:found.start()].strip())[-1]
        subject = re.split(r"\b(?:of|in|on|at|with|from|by|for|to|who|which|that|wearing|holding|under|over|near)\b", before)[0].strip()
        if not subject or re.search(r"\b(?:I|we|you)$", subject, re.I):
            return found[0]  # 主語の代名詞は、drop_pronoun が続きごと直す
        subject = re.sub(r"\s(?:he|she|it|they|I|we|you)\s\w+$", "", subject)  # The man she loves will die
        many, verb = bool(_MANY.search(subject)), found[2]
        if subject.lower() == "there":  # There will be fires
            many = bool(re.match(r"\s(?:\w+\s)?\w+[^su']s\b", english[found.end():]))
        if verb == "be":
            verb = "are" if many else "is"
        elif not many:
            verb = _third(verb)
        if second := found[3]:  # will stop and explode
            joined = many or second in ("the", "a", "an", "his", "her", "their", "its", "my", "then", "will", "be", "no", "never") or second.endswith(("ly", "ing", "ed", "s"))
            verb += " and " + (second if joined else _third(second))
        return found[1] + verb
    # 翻訳モデルは、fixs や fishs と綴り、a elf と書くことがある
    english = re.sub(r"\b([a-z]*[aeiou][a-z]*(?:sh|ch|x))s\b", r"\1es", _WILL.sub(one, english)).replace(" drys ", " dries ")
    return re.sub(r"\b([Aa]) (?=(?!one|once|eu|ewe)[aeio][a-z]{2})", r"\1n ", english)


def lend(text):
    """名前を、よく知られた物に置き換える。(置き換えた文, 戻し方の一覧) を返す。

    同じ物に 2 つの名前を置き換えると、戻すときに見分けられない。使える候補が無い名前は、そのままにする。
    """
    for said, easier in _EASIER:
        text = said.sub(easier, text)
    back = []
    for form, known, english, name in _actions_in(text):
        # 「飛び立つ」「跳ねる」の訳にも jump が出て、見分けられない
        if name.search(text) and not re.search("[飛跳踊]", name.sub("", text)):
            for japanese, word in _KNOWN_ACTIONS:
                if japanese not in text:
                    text = name.sub(japanese + known, text)
                    back.append((word, (english,)))
                    break
    for name, proxies, english in _NAMES:
        if not name.search(text):
            continue
        for japanese, word in proxies:
            if japanese not in name.sub("", text):
                text = name.sub(japanese, text)
                back.append((word, english))
                break
    return text, back


_NOT_WHO = r"(?:in|on|at|and|or|to|into|onto|with|from|by|for|of|off|as|like|while|under|over|through|around|near|down|up|out|before|behind|beside|the|an?|his|her|its|their|is|are|\w+ly)\b"


def _shown(match, english):
    form = (match["form"] or "").lower()
    made = _conjugated(english, {"es": "s", "e": ""}.get(form, form))
    if match["who"]:  # Jumping knights を knights holding a sword の順にする
        made = f"{match['who']} {made}"
    return made[0].upper() + made[1:] if match["head"][0].isupper() else made


def give_back(translated, back):
    """英文の、置き換えた物を、元の物の英語に戻す。英文から落ちていれば、終わりに足す。"""
    for word, english in back:
        if isinstance(english, tuple):  # 動作
            stem = word.rstrip("e")
            # 「ジャンプする人たち」は jumpers と訳される
            translated = re.sub(rf"\b({stem})er(s?)\b", lambda match: ("P" if match[1][0].isupper() else "p") + ("eople " if match[2] else "erson ") + stem + "ing", translated, flags=re.I)
            translated, count = re.subn(rf"\b(?P<head>{stem})(?P<form>es?|ed|ing|s)?\b(?:(?<=ing) (?P<who>(?!{_NOT_WHO})[a-z]+)\b)?",
                                        lambda match: _shown(match, english[0]), translated, flags=re.I)
            if not count:
                translated = translated.rstrip(" .") + ", " + _conjugated(english[0], "ing")
            continue

        def named(match):
            thing, article = match["thing"].lower(), match["article"] or ""
            plural = thing.endswith(("s", "ves")) and not thing.startswith("glass") and thing not in ("bus", "tennis")
            made = english
            if plural and not _NO_PLURAL.search(english) and not re.search("[^s]s$", english):
                made = (english[:-1] + "ies" if re.search("[^aeiou]y$", english) else english[:-3] + "men" if english.endswith("man")
                        else english + ("es" if english.endswith(("ss", "x")) else "s"))
            if article.strip().lower() in ("a", "an"):
                if _NO_PLURAL.search(english) and not english.endswith(("tengu", "geisha", "samurai", "shamisen", "yukata", "kimono", "pot")):
                    article = "Some " if article[0] == "A" else "some "
                else:
                    article = article[0] + ("n " if re.match("[aeiou]|hour", english, re.I) else " ")
            elif made is english and thing in _MASS and not _NO_PLURAL.search(english) and not match["held"] and not _DESCRIBED.search(translated[:match.start()]):
                made = ("an " if re.match("[aeiou]|hour", english, re.I) else "a ") + english
            if not article and match.start() == 0 and match["thing"][0].isupper():
                made = made[0].upper() + made[1:]
            return (match["held"] or "") + article + made
        translated, count = re.subn(rf"\b(?P<held>(?:the|his|her|its|their|my|your|this|that|some|of) )?(?P<article>an? )?(?P<thing>{word})\b", named, translated, flags=re.I)
        if not count:
            translated = translated.rstrip(" .") + ", " + english
    return translated
