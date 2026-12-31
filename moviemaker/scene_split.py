"""指示の文を、続けて起きる出来事ごとの場面に分ける。

場面は別々に作るので、どの場面の文も、それだけで絵になるように、省かれた主語と、全体に掛かる説明（画風、背景、カメラ）を足す。
"""
import re

from . import folk_tales, one_cut, scene_ask, scene_look, scene_partner, scene_place

_TIMES = "明け方|夜明け|早朝|朝|昼間|昼|夕暮れ|夕方|真夜中|深夜|夜|春|夏|秋|冬"
_LEADS = re.compile(r"^\s*(?:その後|そのあと|それから|次に|次は|つぎに|続いて|やがて|最後に|最後は|さいごに|そして|すると|まず|はじめに|最初に|最初は|今度は|しかし|だが|でも|突然|急に|いきなり|ふと(?=[^い])"
                    r"|(?:and then|then|after that|finally|next|suddenly)\b)(?![なのもるを])[、,\s]*", re.I)
# 出来事ではなく、動画の全体に掛かる指定。作り直しに足した変え方（夜にして、雨を降らせて）と、カメラや背景。
# パンダ、カメラマン、「画面が割れる」は、映る物なので含めない
_WHOLE_MOVIE = re.compile(r"(?:に|く|と)して$|^(?:背景|照明(?!が)|画角|構図|全体|アングル|視点|ズーム|カメラ(?!マン|屋|店|女子|を(?:持|構|手に|拾|買|落|首|肩)|が(?:壊|落|割))|画面(?=[をはの全]|に(?!.*(?:表示|映|出|文字)))"
                          r"|パン(?=する|して|アップ|ダウン|で(?:追|見)))|^(?:もっと|もう少し|もうちょっと)|(?:さ|ら|着)せて$|も出して$|ないで$"
                          r"|を(?:追加して|削除して|変更して|強調して|足して|消して|増やして|減らして|変えて|替えて|外して|入れて|加えて|使って)$")
_SENTENCE = re.compile(r"[。．！？!?\n]+|\.(?=\s|$)|;")
_CLAUSE = re.compile(r"[、，]+|(?<=[てで])(?=その後|そのあと|それから|次に|続いて|やがて|最後に)|,\s+")
_FIGURES = re.compile(r"(?:^|(?<=[\s　、。,，．.]))(?:長さは?[:：]?\s{0,3}|全部で|合計で?)?(?:(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}分(?:半|間)?\s{0,3}(?:(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒間?)?|(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}(?:秒間?|fps|seconds?|secs?|s))(?:で|くらい|ぐらい|ほど)?[\s　。、.,]*$", re.I)
# 「シーン1：」「【場面2】」「転：」「(3)」「2. 」。見出しの所で場面が替わり、見出しは映さない
_HEADING = re.compile(r"[【\[](?:(?:シーン|場面|カット)\s*)?(?:[0-9０-９一二三四五六七八九十]{1,3}|[起承転結])[】\]]|(?:シーン|場面|カット|\b(?:scene|shot|cut))\s?[0-9０-９一二三四五六七八九十]{1,3}\s?(?:[:：.．、)）]|(?<=\s))"
                      r"|(?:^|(?<=[\s　。]))[起承転結][:：]|(?:^|(?<=[\s　。]))[(（][0-9０-９]{1,2}[)）]|[①-⑳]|^[ \t　]{0,8}[一二三四五六七八九十]、|^[ \t　]{0,8}[0-9０-９]{1,2}[.．)）、](?![0-9])", re.M | re.I)
_BULLET = re.compile(r"^[ \t　]{0,8}[・●■◆\-*]", re.M)
_NUMBERED = re.compile(r"\s{1,3}(?=[0-9０-９]{1,2}[.．)）](?![0-9]))")
_PART = "\x01"  # 見出しのあった所の印
_STOPS = "うくぐすつぬぶむるた"
# 句点の代わりに使われる区切り。空白は、前も後ろも動きで終わるときだけ（歩いてくる 立ち止まる）
_BREAK = re.compile(rf"\s?[→⇒➡]\s?|(?<=[{_STOPS}])(?:…+|・・+|/|／)|(?<=[{_STOPS}])[ 　]{{1,3}}(?=[^\s　。、]{{1,40}}[{_STOPS}](?:[\s　。、]|$))")
_QUOTED = re.compile("「[^」]*」|『[^』]*』|\"[^\"]*\"")
_HELD = 0xF0000  # 台詞の代わりに置く文字。貼り付けた文にある絵文字の書体（U+E000 から）とは、重ならない

# 頼む言い方。絵にはならない
_FILLER = re.compile(r"(?:^|(?<=[、。\n]))(?:えっと|えーと|ええと|あのー?|なんか|むかしむかし|昔々|昔むかし|むかし昔|昔|ある[日時]|あるとき)、")
_PLEASE = re.compile(r"(?<=[てで])(?:ください|下さい|ほしい(?:です)?|欲しい(?:です)?|くれ|ね|よ)$")
_SPOKEN = re.compile(rf"(?<=[{_STOPS}])(?:んだけど|んですけど|のですが|んです|のです|んだ|よね|よ|ね|の|さ|わ)$")
_ORDER = re.compile(r"(?:(?<=[^で])で)?(?:よろしく)?お願い(?:いた)?します$|よろしく$")
_MOVIE = re.compile(r"(?:(?:みたいな|ような|という|といった)?(?:感じの|シーンの|場面の|様子の)?|の)(?:(?:商品)?(?:紹介|宣伝|広告|PR|観光|旅行|記念|プロモーション))?(?:ショート)?(?:動画|映像|ムービー|ビデオ|CM|ＣＭ|コマーシャル|(?<=の)(?:PR|ＰＲ|PV|MV))"
                    r"(?:を|が|に|で)?(?:作って|作成して|生成して|つくって|作りたい|作成|生成|見たい|して)?(?:ください|下さい|ほしい|欲しい|くれ)?(?:です)?$")

_ENDS = re.compile(r"(?:[うくぐすつぬぶむる]|[てで]|た|(?:ん|い)だ)$")      # 走る、走って、走った
_GOES_ON_WITH = re.compile(r"(?:[をにがはへでと]|から|まで).*[いきぎしちにびみりえけげせてねべめれ]$|を(?:[^、。を]*に)?(?:茹で|ゆで|撫で|なで|奏で)$")  # 旗を立て、月面を歩き。文の途中でだけ、出来事と読む（夕焼け、は物の名前）
_WHEN = re.compile(rf"(?<=[{_STOPS}])と$")  # 夜道を歩いていると、忍者が現れる。先に起きること
_TOGETHER = re.compile(r"(?:ながら|つつ|まま|ように|ために|ので|から|けど|けれど|とき|時|ところ)$")
_LOOK = re.compile(r"(?:風|調|画質|雰囲気|アニメ|実写|映画|構図|照明|光|ライティング|スタイル|高画質|リアル|に|(?<![んい茹撫奏])で)$")
_STEMS = re.compile(r"(?:立ち止まり|止まり|座り|走り|歩き|跳び|飛び|転び|笑い|泣き|構え|振り向き|振り返り|起き|倒れ|叫び|踊り|眠り|逃げ|食べ|飲み|隠れ|立ち上がり)$")  # 物の名前（祭り）と見分けられる物だけ
# 様子を言う「て」。続く動きと同じ画面にある
_MANNER = re.compile(r"(?:なびかせ|翻し|広げ|揺らし|持っ|着|被っ|かぶっ|背負っ|浴び|抱え|抱い|連れ|乗っ|(?<![び旅巣])立っ|座っ|構え|履い|まとっ|手にし|並ん|つない|繋い|使っ|向かっ)[てで]$")
# 「背が高い男が」の主語は、男。「庭では」「朝ごはん」の「は」は、主語を示さない
_SUBJECT = re.compile(rf"^([^、がは]{{1,8}}が[^、がはを]{{0,6}}[いたる][^ぁ-ん、がは][^、がは]{{0,10}}?|.{{1,24}}?)(?:(?<!しゃ)が(?![るっりらん])|(?<![でに])は(?!し|い|や|ん))")
_WHO = (r"人|(?<![帽椅団菓扇調様障餃冊梯硝獅電原格種粒])子|子供|少年|青年|[山画作曲楽険真術芸道理明門論]家|敵|主|サンタ|男|女|性|者|師|員|生|母|父|兄|弟|姉|妹|娘|息子|王|姫|妃|侍|騎士|兵士|武士|戦士|忍者|魔女|家来|主人公|主婦|夫婦|家族|監督|女優|俳優|客|孫|刑事|泥棒|賊|僧|巫女|赤ちゃん|カップル|アイドル|モデル|ダンサー|シェフ|バリスタ|ランナー|ボクサー"
        r"|[選歌騎助投捕打相]手|さん|ちゃん|くん|君|様|たち|達|ども|[歳才]|太郎|花子")
_BEAST = r"猫|ネコ|ねこ|犬|イヌ|いぬ|馬|熊|クマ|鳥|狼|狐|狸|猿|鹿|虎|獣|竜|龍|怪獣|うさぎ|ウサギ|ライオン|ドラゴン|ロボット|パンダ|ゾウ|象|キツネ|タヌキ|ペンギン|イルカ|クジラ|魚|鬼|妖精|天使|悪魔|幽霊|ゾンビ|キジ"
_HUMAN = re.compile(rf"(?:{_WHO})$")
_ALIVE = re.compile(rf"(?:{_WHO}|{_BEAST})$")
_LADY = re.compile("女|娘|母|姉|妹|姫|妃|婦|お嬢")
_BY_HAND = re.compile(r"を(?:[^、。を]{0,8}に)?(?:吹き消|開け|かけ|注|入れ|混ぜ|切[らりるれっ]|盛|加え|[乗の]せ|塗|飾|包|焼)")  # 物が主役にならない動き（バターが溶ける。シロップをかける）
_PUTS_IT = re.compile(r"^[^をがは]{0,20}[にで](?:入れ|乗せ|載せ|のせ|焼[いくき]|並べ|置[いくき]|しま[いうっ]|渡[しす]|飾[っりる]|包[みむん]|注[いぎぐ])")
_ALSO = re.compile(rf"^[^、をがは]{{0,12}}(?:{_WHO}|{_BEAST})も")
# 主役の周りで起きること。続く文の主役にはならず、起きている間も、主役は画面にいる
_AROUND = re.compile(rf"(?:雨|雪|風|嵐|雷|霧|雲|空|日|夕日|朝日|太陽|月|星|虹|花火|光|明かり|照明|電気|煙|湯気|炎|火|音|波|桜|花びら|落ち葉|警報|サイレン|電話|ベル|鐘|チャイム|アラーム|しぶき"
                     rf"|目|瞳|髪|(?<![選歌騎助投捕打相転運])手|足|腕|尻尾|しっぽ|耳|翼|羽|涙|口|顔|表情|ドア|扉|窓|幕|画面|ロゴ|文字|(?:^|[、のに])(?:{_TIMES}))$")
_SENSED = re.compile("^[^、]{1,20}[がは](?:見え|聞こえ)")  # 窓から海が見える
_NOBODY = re.compile(r"^(?:誰|だれ|何|なに)も")  # 誰もいない。主語は足せない
# コーヒーを淹れるバリスタ、踊る女の子。物の名前で終わる文も、初めの場面になる
_NAMED = re.compile(rf"[{_STOPS}]((?:{scene_look.WORDS})?(?:[^ぁ-ん、]{{1,12}}|[^ぁ-ん、]{{0,4}}(?:[^ぁ-ん、]の)?(?:子ども|こども|子|お[じば][いあ]|お[^ぁ-ん、]|おじ|おば|うさぎ|ねこ|いぬ|[^ぁ-ん、]{{1,6}}))(?:さん|ちゃん|くん)?(?:たち)?)$")
_CLOSE = re.compile(r"^[^、]{1,30}(?:の(?:(?:ど|ド|クローズ)?アップ|手元|足元|横顔|後ろ姿)|をアップで(?:映す|写す|撮る)?)$")  # 文字盤のアップ。1 つの画面になる
_SEASONS = re.compile(rf"^(?:(?:{_TIMES})は[^、はがを]{{1,12}}、?){{3,}}$")  # 春は桜、夏は海、秋は紅葉
_IN_ORDER = re.compile(r"(?:(?:の|を)?順番?(?:で|に)|を(?:順番|順)に|を(?:それぞれ|順番に))(?:映して|見せて|流して)?$")  # 屋台、金魚すくい、花火の順で
# 短い画面を続けて見せる動画。続く並びは、1 つずつ別の画面になる。「猫の動画。白い毛、青い目」は、1 匹の様子なので含めない
_MONTAGE = re.compile(r"(?:CM|ＣＭ|コマーシャル|PV|MV|予告編?|ダイジェスト|総集編|スライドショー|[Vv]log|ブイログ|(?:思い出|旅行|オープニング|エンディング|紹介|宣伝|PR|観光|プロモーション)の?(?:動画|映像|ムービー|ビデオ)|(?<=の)(?:PR|ＰＲ)|(?:怖い|こわい)話|ホラー(?:動画|映像|ムービー))$")
_MAKE_IT = re.compile("(?:を|が)?(?:作って|作成して|生成して|つくって|作りたい|作成|生成)?(?:ください|下さい|ほしい|欲しい|くれ)?(?:です)?$")
_HOW_TO = re.compile("[^、。を]{1,20}(?:使い方|作り方|使用方法|方法|手順|やり方)(?:を(?:説明|解説|紹介|案内)する)?")
_MATCH = {"剣道": "二人の剣士", "フェンシング": "二人の選手", "柔道": "二人の柔道家", "空手": "二人の空手家", "相撲": "二人の力士", "ボクシング": "二人のボクサー", "卓球": "二人の選手", "テニス": "二人の選手"}  # 向かい合う 2 人が出る試合
_ONE_OF = re.compile("^(?:二人|2人|２人|三人|3人|３人)の([^、。]{1,10})$")
_GRABBED = re.compile("^((?:突然|いきなり|急に)?[、]?[^、。がは]{0,8}手)が((?:肩|腕|足首|足|髪|首|口)を)")
_BESIDE = re.compile("^((?:突然|いきなり|急に)?[、]?|[^、。がは]{1,12}(?:たら|ると|くと)、?)(隣|横|後ろ|背後|目の前|足元|足下|頭上|そば|近く)(?=[にへ][^、。がは]{0,8}[^、。がは]が)")
_COOKING = re.compile("^(?:(?:簡単)?(?:料理|レシピ|クッキング|お菓子作り))$")
_GROWS = re.compile("^(.{1,12})の(?:成長|一生|一日|1日|１日|日常|休日|旅|冒険|物語)(?:記録|日記)?$")
_COUPLE = re.compile("^(?:男女|二人|2人|２人|カップル|夫婦|恋人(?:たち|同士)?)$")
_BY_ONESELF = re.compile("^(?:(?:たった)?(?:一人|1人|１人|ひとり)(?:ぼっち|きり)?|単独)で")
_MILESTONE = re.compile("(?:出会い|デート|プロポーズ|告白|結婚式?|出産|誕生|入学式?|卒業式?|就職|旅立ち|別れ|再会|乾杯)$")
_NEXT = re.compile(r"^(?:最後に|最後は|次に|次は|それから|続いて)")
_ALL_SEASONS = re.compile("^(?:春夏秋冬|四季)の(?:日本の)?([^、。をがは]{1,12}?)(?:の(?:移り変わり|変化|移ろい))$|^(?:春夏秋冬|四季)の(?!森|里)([^、。をがは]{1,12}?)$|^([^、。をがは]{1,12}?)の四季(?:の(?:移り変わり|変化|移ろい|風景|景色))?$")
_HOURS, _YEAR = "明け方|夜明け|早朝|朝|昼間|昼|夕暮れ|夕方|真夜中|深夜|夜", "春|夏|秋|冬"
_PLACE_LOOK = re.compile(rf"^[^、がは]{{1,8}}が[^、がは]{{0,6}}[{_STOPS}](?=[^ぁ-ん、]{{1,8}}[でをに][^、がは]{{0,12}}[がは])")  # 桜が舞う公園で少女が踊る。主役は、少女
_TIME_PASSES = re.compile(rf"^(?:{_TIMES}|日暮れ|(?:猛|大)?吹雪|(?:大)?雨|(?:大)?雪|嵐|霧|明るく|暗く|静かに|晴れ)(?:に|と)?(?:なる|なって|なった|変わる)")
_PRONOUN = re.compile(r"^(?:彼女|彼ら|彼|それら|それ|その子|この子|みんな|全員)(?=[がは])")
_EVERYONE = re.compile("たち$|達$|ども$|家族|群れ|[0-9０-９一二三四五六七八九十数何全大勢][人匹頭羽]$|々$")
_COMES = re.compile(r"^[^、が]{0,40}が[^、]{0,40}?(?:現れ|あらわれ|出てき|出てく|やって[来く]|飛び出|近づいてく|近づいてき|襲いかか|襲ってく|襲ってき|立ちはだか|釣れ|かか(?:る|った)|走って[来く]|駆けつけ|駆け寄って[来く]|集まって[来く])|^(?:敵|怪物|モンスター|追っ手)[^、]{0,6}が[^、]*来")  # 途中から出てくる相手

_VERB = (r"(?:is|are|was|were|has|have|had|(?!this|his|its)[a-z]+s|[a-z]+ed|ran|fell|sat|stood|went|came|saw|took|held|rode|flew|swam|sang|ate|drank|threw|woke|found|began|left|met|fought|won|lost|broke|rose|shone|blew|grew|drove|slept|wept)")
_ENGLISH_SUBJECT = re.compile(rf"^((?:an?|the|two|three|my|his|her)(?:\s+[a-z-]+){{1,4}}?)\s+{_VERB}(?=\s|$)", re.I)
_ENGLISH_NAME = re.compile(rf"^((?!Camera|This|That|There|Slow|Soft|Then|It|He|She|They)[A-Z][a-z]+)\s+{_VERB}(?=\s|$)")
_ENGLISH_MANY = re.compile(r"^((?!it\b|he\b|she\b|they\b)(?:[a-z]+\s+){0,3}?(?:[a-z]{2,}[^s\s]s|children|people|men|women|fish|sheep))\s+(?!in\b|on\b|at\b|of\b|and\b|with\b|from\b|by\b|for\b|to\b|over\b|under\b|around\b|into\b|onto\b|off\b|up\b|down\b|away\b|back\b|out\b|through\b|across\b|along\b|toward|behind\b|near\b|before\b|after\b|everywhere\b|an?\b|the\b|it\b|its\b|him\b|her\b|his\b|their\b|them\b|[a-z]+ing\b|[a-z]+ly$)[a-z]+(?=\s|$)", re.I)
_ENGLISH_PRONOUN = re.compile(r"^(?:it|he|she|they)\s+", re.I)
_ENGLISH_GOES_ON = re.compile(rf"^(?:and\s+(?!the\b|an?\b){_VERB}(?=\s|$)|(?!is\b|his\b|its\b|this\b)[a-z]+s\s+(?:an?|the|it|him|her|into|to|away|around|up|down|back|at|out)\b)", re.I)


def _english_subject(text):
    for form in (_ENGLISH_SUBJECT, _ENGLISH_NAME, _ENGLISH_MANY):
        if (found := form.match(text)) and not re.match(r"(?:the )?camera\b", text, re.I):
            return found[1]
    return ""


_ASKED = re.compile(r"^(?:please\s+)?(?:make|create|generate)\s+(?:me\s+)?(?:an?\s+)?(?:short\s+)?(?:video|movie|clip|animation)\s+(?:of|about|where|with|in which)\s+", re.I)
_LENGTH_FIRST = re.compile(r"^(?=[0-9０-９])(?:(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}分(?:半|間)?\s{0,3})?(?:(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒間?)?(?:で|の間に)[、\s]*(?=.)")
_ROLE = re.compile("^(?:主人公|主役|登場人物|タイトル|題名|内容|あらすじ|ストーリー)(?:は)?[:：]\\s*")
_ENGLISH_HUMAN = re.compile(r"\b(?:man|woman|boy|girl|knight|samurai|ninja|soldier|king|queen|prince|princess|child|kid|chef|dancer|singer|player|detective|astronaut|witch|wizard|mother|father|person)$|^[A-Z][a-z]+$", re.I)


_MADE_IN = re.compile(r"(?:を|で)?\s{0,3}(?:(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}分\s{0,3})?(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒(?:くらい|ほど)?で(?=(?:作|生成|つく)[^、。]{0,10}$)")
_SO_THAT = re.compile(r"(?<=[うくぐすつぬぶむる])ようにしてください$")
_SIGHT = re.compile(rf"(?<=[{_STOPS}])(?:様子|シーン|場面|ところ)(?:を(?:作って|作成して|生成して|映して|見せて))?$")


_ONE_DAY = re.compile(rf"(?P<doing>[^。]+[{_STOPS}])(?P<who>(?:[一-龥ァ-ヶー]{{1,8}}の(?![春夏秋冬]の))?(?:[^。、をがはでにの]{{0,6}}(?:{_WHO}|{_BEAST})|[一-龥ァ-ヶー]{{1,10}}))の(?:(?:平凡な|忙しい|楽しい|ある|[春夏秋冬]の)?(?:一日|1日|１日|日常|毎日|休日|朝|物語|お話|話|ストーリー))$")


def _wording(sentence):
    """頼む言い方（〜する動画を作ってください、〜するの）を外す。残りが動画の題名だけなら、(題名, True) を返す。"""
    text = _ROLE.sub("", _LENGTH_FIRST.sub("", _FIGURES.sub("", sentence).strip()))
    text = _MADE_IN.sub("を", text)
    text = _FIGURES.sub("", _ORDER.sub("", text)).strip()
    text = _SO_THAT.sub("", text)
    text = _PLEASE.sub("", text)
    if (movie := _MOVIE.search(text)) and movie[0]:
        text = _FIGURES.sub("", text[:movie.start()] + "、").rstrip("、").strip()
        if text.endswith(("を紹介する", "についての")) or _HOW_TO.fullmatch(text) or not _ENDS.search(text):
            if _HOW_TO.fullmatch(text) or re.fullmatch("(?:新?商品|製品|会社|店|お店)?(?:の)?(?:紹介|宣伝|広告|PR)", text):
                return "", True  # 何の動画かを言うだけで、映る物が無い
            return re.sub("(?:を紹介する|についての|の)$", "", re.sub(r"^(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒(?:間|くらい|ほど)?の(?=.)", "", text)), True
    text = _SIGHT.sub("", text)
    text = re.sub(r"(?<=[てで])(?:完成|出来上がり|できあがり)(?:する|した)?$", "", text)  # ソースをかけて完成
    if "、" in text and (day := _ONE_DAY.match(text)):  # 起きて、歯を磨いて、学校に行く女の子の一日
        who = day["who"]
        text = day["doing"] if _SUBJECT.match(day["doing"]) else f"{who}が{day['doing']}"
    return _SPOKEN.sub("", text), False


def _listed(sentence, montage):
    """画面の並び（屋台、金魚すくい、花火の順で）を、（画面の並び, 全体に掛かる説明の並び）にする。並びでなければ None。

    montage は、前の文が、短い画面を続けて見せる動画の題名か。1 つの画面の様子を並べた文（カフェ、窓際の席、雨）は、分けない。"""
    text = _ORDER.sub("", sentence)
    if "、" not in text:
        text = _MOVIE.sub("", text)
    if found := _ALL_SEASONS.match(text):
        return [f"{_PART}{season}の{found[1] or found[2] or found[3]}" for season in "春夏秋冬"], []
    ordered = _IN_ORDER.search(text)
    items = [part.strip() for part in re.split("[、，]+", text[:ordered.start()] if ordered else text) if part.strip()]
    around = []
    if len(items) > 2 and (_MOVIE.search(items[0]) or _MONTAGE.search(items[0])):
        montage = montage or bool(_MONTAGE.search(items[0]))
        title = _wording(items.pop(0))[0]
        around = [title] if title else []
    if len(items) < 2 or any(_LOOK.search(item) or _WHOLE_MOVIE.search(item) or _TOGETHER.search(item) or _MANNER.search(item) for item in items):
        return None
    clock = any(all(re.match(f"(?:{words})の(?!中)", item) for item in items) and len({re.match(words, item)[0] for item in items}) == len(items) for words in (_HOURS, _YEAR))
    names = [item for item in items if not any(form.search(item) for form in (_ENDS, _WHEN, _GOES_ON_WITH, _STEMS)) and "が" not in item]
    if any(item not in names and not _ENDS.search(item) for item in items):
        return None  # 歩いていると、戦いになり。続く出来事で、画面の並びではない
    if not (clock or ordered and names or len(items) > 2 and names and (
            montage or sum(bool(_MILESTONE.search(item)) for item in items) > 1 or all(item in names for item in items[:-1]) and (_NEXT.match(items[-1]) or all(len(item) > 7 for item in items[:-1])))):
        return None
    told = [_SIGHT.sub("", _LEADS.sub("", item)) for item in items]  # コーヒーを淹れる様子
    return [_PART + text if item in names else text for item, text in zip(items, told)], around


def _sentence(text, english, days):
    """1 つの文を、（出来事の並び, 全体に掛かる説明の並び）に分ける。days は、朝、昼、夜と、時を追って書かれた文か。"""
    if not english and _WHOLE_MOVIE.search(text) and not _LEADS.match(text) and "、" not in text:
        return [], [text]
    clauses = [part.strip() for part in _CLAUSE.split(text) if part.strip()]
    if not english and len(clauses) > 2 and re.search("[^、]に(?:なる|育つ|変わる)まで$", clauses[-1]) and all(re.search("[てで]$", part) for part in clauses[:-1]):
        clauses[-1] = clauses[-1][:-2]  # 生まれて、歩いて、大人になるまで。大人になるのも、映す
    if not english and _SEASONS.match(text) and not any(_ENDS.search(part) for part in clauses):
        of_all = re.search(r"(?<=.)の(?:日本の|美しい)?(?:四季|一年|1年|一日|1日|季節|風景|景色)$", text)
        clauses[-1] = clauses[-1][:len(clauses[-1]) - len(of_all[0])] if of_all else clauses[-1]
        return [_PART + re.sub(rf"^({_TIMES})は", r"\1の", part) for part in clauses], ["日本"] if of_all and "日本" in of_all[0] else []
    if not english and _NAMED.search(text) and one_cut.scenes(text)[0] < 2 and not _LEADS.match(text) and not any(_ALIVE.search(part) for part in clauses[:-1]):
        return [text], []
    joint = ", " if english else "、"
    many = not english and one_cut.scenes(text)[0] > 1
    if len(clauses) > 1:  # 句が 1 つなら、数えるまでもない。長い文を貼っても、画面を待たせない
        # 「て」が続く文（走って、切って、倒れ込む）は、順に起きること
        chained = sum(bool(re.search("[てで]$", part)) and (not _MANNER.search(part) or bool(at and re.search("に座って$|が[^、]*に乗って$", part))) and not _WHOLE_MOVIE.search(part) for at, part in enumerate(clauses[:-1])) > 1
        around = (first := _SUBJECT.match(text)) and not _AROUND.search(first[1])  # 少女が笑う、髪がなびく、花びらが舞う。ひとつの画面
        acts = sum(not (around and (who := _SUBJECT.match(part)) and _AROUND.search(who[1])) and not _MANNER.search(part) and not _WHOLE_MOVIE.search(part) and not _TOGETHER.search(part) and not _LOOK.search(part)
                   and bool(_ENDS.search(part) or _GOES_ON_WITH.search(part)) for part in clauses)
        many = many or not english and (chained or acts > 2 or len({found[0] for part in clauses if (found := re.match(rf"(?:{_TIMES})(?=は|に)", part))}) > 1)
    events, around, waiting, before = [], [], [], ""
    for at, clause in enumerate(clauses):
        lead = _LEADS.match(clause)
        told = _FIGURES.sub("", _SPOKEN.sub("", clause[lead.end():].strip() if lead else clause))
        if not told:
            continue
        last = at == len(clauses) - 1
        when = not english and bool(_WHEN.search(told)) and not re.search(r"(..)\1と$", told) and not last
        if when:
            told = told[:-1]
        if english:
            act = bool(lead or _english_subject(told) or _ENGLISH_PRONOUN.match(told) or events and _ENGLISH_GOES_ON.match(told))
            told = re.sub(r"^and\s+", "", told, flags=re.I) if act else told
        elif lead or when:
            act = True
        else:
            act = not (_WHOLE_MOVIE.search(told) or _TOGETHER.search(told) or _LOOK.search(told)) and bool(
                _ENDS.search(told) or last and told.endswith(("ない", "ません", "ます")) or not last and (_GOES_ON_WITH.search(told) or events and _STEMS.match(told)))
        if not act:
            half = (_TOGETHER.search(told) or english or not _WHOLE_MOVIE.search(told) and (
                _SUBJECT.match(told) and told.endswith("に")  # おじいさんは山へ芝刈りに、おばあさんは…
                or not last and _ALIVE.search(told) and not re.search("[をにがはで]", told)  # 犬、猿、キジが
                or days and re.fullmatch(_TIMES, told)))
            (waiting if half else around).append(told)
            continue
        if lead and not english and not waiting and _NEXT.match(clause) and not re.search("[をにがはで、]", told) and not _ENDS.search(told):
            events.append(_PART + told)  # 最後に星空。物の名前だけの画面
            before = told
            continue
        whole = joint.join([*waiting, told])
        waiting = []
        # 1 つの画面に映る物（犬が走り、鳥が飛ぶ）と、動作の様子（髪をなびかせて、走る）は、分けない
        apart = lead or when or many and not _MANNER.search(before) or english or before == "と" or (
            not _SUBJECT.search(told) and not re.search("(?<![立当捨建育慌撫茹])[てで]$", before))
        if events and not apart:
            events[-1] += "、" + whole
        else:
            events.append(whole)
        before = "と" if when else told
    if waiting and events:
        events[-1] += joint + joint.join(waiting)
        waiting = []
    return events, [*around, *waiting]


def _place_of(subject, does=""):
    """「夜の街を車」を「夜の街で車」にする。次の場面でも、同じ場所にいる。「帽子をかぶった少年」は、そのまま。"""
    if not re.search("歩|走|散歩|進|駆|泳|漂|旅|飛|渡|登|巡|滑|昇|降|横切|通|流|行|来|舞|落", does):
        subject = re.sub(rf"^.+を(?=[^{_STOPS}っをにで]+$)", "", subject)  # フリスビーを犬がくわえる。フリスビーは、場所ではない
    subject = re.sub(r"^[^、をにでがは]{1,6}から(?=(?:別の|大きな|小さな)?[^ぁ-ん]{1,8}$)", "", subject)  # 後ろから別の車。次の場面では、もう後ろからは来ない
    return re.sub(rf"^(.+)[をにへ](?=[^{_STOPS}っをにでへ]+$)", r"\1で", scene_place.without(subject))


def _meant(word, people, main):
    """彼女、彼が、前に出たうちの誰か。決まらなければ、書かれたままにする。"""
    if word in ("みんな", "全員", "彼ら", "それら"):
        return main if _EVERYONE.search(main) else word
    if word in ("それ",):
        return main or word
    if word in ("彼女", "彼"):
        fits = [name for name in people if bool(_LADY.search(name)) == (word == "彼女")]
        unsure = [name for name in people if not re.search("男|少年|父|兄|弟|息子|王", name)] if word == "彼女" else []
        return (fits or unsure or [word])[-1] if people else main or word
    return (people or [main or word])[-1]


_BOTH = re.compile(r"^(?:二人|2人|２人|ふたり)(?=[がは])|^(?=(?:二人|2人|２人|ふたり)で|お互い|(?:手|腕)を(?:つな|繋|組)|(?:[^、。がはを]{1,8}て)?(?:見つめ|抱き|笑い|語り|話し)合)")
_MEETS = re.compile(r"[がは](?:[^、がはを]{1,10}で)?([^、がはをでに]{1,14})[とに](?:出会|知り合|再会|会[いうっ])")
_SEES = re.compile(r"^[^、がは]{1,12}が[^、がは]{1,10}のを(?:見|聞|待|眺)")  # 花が咲くのを見て喜ぶ。喜ぶのは、花ではない


def _pair(before, who):
    """2 人のことを、続く場面で「二人」と書いたときの、2 人の名前。決まらなければ空。"""
    before, who = (re.sub("^.+で(?=.)", "", one) for one in (before, who))  # 屋上で女の子
    if re.search("[^、]と[^、]", who) and all(_ALIVE.search(one) for one in who.split("と")):
        return who
    alone = before and "と" not in before + who and before != who and _ALIVE.search(before) and _ALIVE.search(who)
    return f"{before}と{who}" if alone and not (_EVERYONE.search(before) or _EVERYONE.search(who)) else ""


def _with_subjects(events, english, main=""):
    """2 つ目からの出来事に、省かれた主語を足す。場面は別々に作るので、書かないと、別の人になるか、誰も映らない。"""
    told, people = [], [main] if main else []
    pair = ""  # いちばん後に一緒にいた 2 人
    single = main  # いちばん後に出た、1 人か 1 匹の主役
    for event in events:
        if event.startswith(_PART):  # 「カット1: 朝の街」。物の名前だけの場面
            told.append(event[1:])
            if not english and _ALIVE.search(event) and not re.search("[をがは、]", event):  # 着物の女性。次の「抹茶を飲む」は、この人
                main = event[1:]
                if _HUMAN.search(main):
                    people.append(main)
            continue
        if english:
            if found := _english_subject(event):
                people.append(main := found)
            elif re.match(r"they\s", event, re.I) and len(people) > 1 and not re.search("s$|children|people|men$|women", main):
                event = f"{people[-2]} and {people[-1][0].lower() + people[-1][1:] if re.match('(?:an?|the) ', people[-1], re.I) else people[-1]} {event[5:]}"
            elif main:
                if re.match(r"(?:he|she)\s", event, re.I) and (humans := [name for name in people if _ENGLISH_HUMAN.search(name)]):
                    main = humans[-1]
                event = f"{main} {_ENGLISH_PRONOUN.sub('', event)}"
            told.append(event)
            continue
        if main and not _PRONOUN.match(main + "が"):
            event = _PRONOUN.sub(lambda found: _meant(found[0], people, main), event)
        if pair and (both := _BOTH.match(event)):
            event = (pair if both[0] else f"{pair}が") + event[both.end():]
            main = pair
        if single and _EVERYONE.search(main) and _BY_ONESELF.match(event):
            main = single  # ロボットが目覚める。仲間たちは動かない。一人で外へ出る。出るのは、ロボット
        if main and _ALIVE.search(main) and main not in event:  # 誰の肩か、誰の隣かが無いと、カメラの前の人（me、you）に訳される
            event = _GRABBED.sub(lambda found: f"{found[1]}が{main}の{found[2]}", _BESIDE.sub(lambda found: f"{found[1]}{main}の{found[2]}", event))
        event = re.sub("^([^、。をがはにでも]{1,8})も(?=[^、。もい][^、。も]*$)", lambda found: f"{found[1]}が" if found[1] in people and found[1] != main else found[0], event)  # 刑事も飛ぶ
        if (group := _ONE_OF.match(main)) and re.match("(?:一人|1人|１人)が", event):
            event = f"一人の{group[1]}{event[2:]}"  # 二人の侍が斬り合う。一人が倒れる
        body = re.sub(rf"^(?:{_TIMES})(?:、|(?:は|に)(?=[^、]*が))", "", event)
        body = _PLACE_LOOK.sub("", body)
        main = "" if re.match(rf"(?:{_TIMES})は", event) else main  # 春は桜が咲き、夏は花火が上がり。前の季節の物は、もう映らない
        found = None if main and _SEES.match(body) else _SUBJECT.match(body)
        named = _NAMED.search(event)
        if named and not (main and found):
            main = named[1]
            told.append(event)
        elif _TIME_PASSES.match(event) or _NOBODY.match(event) or _SENSED.match(body) or found and _AROUND.search(found[1]):
            # 遠くに塔が見える、宇宙船。人や動物でない物は、見る側にならない。場所は、carry が足す
            shown = main and main not in event and not (scene_place.is_place(main) and not _ALIVE.search(main) or _SENSED.match(body) and not _ALIVE.search(main))
            told.append(f"{event}、{main}" if shown else event)
        elif found:
            who = _place_of(found[1].split("、")[-1] if not _ALIVE.search(found[1].split("、")[0]) else found[1], body[found.end():])
            pair = "" if len({name for name in (*people, who) if not _COUPLE.search(name)}) > 2 else _pair(main, who) or pair  # 3 人いれば、どの 2 人かは決まらない
            # 侍が歩く。敵が現れる。歩いていく。歩くのは、侍。少年が走る。電車が来る。乗り込む。乗り込むのは、少年
            if not main or not (_COMES.match(event) or _PRONOUN.match(event) or _ALIVE.search(main) and not _ALIVE.search(who)):
                main = who
            if met := _MEETS.search(event):
                pair = _pair(who, met[1]) or pair
            told.append(event)
        elif main and people and not _ALIVE.search(main) and _PUTS_IT.match(event):
            told.append(f"{people[-1]}が{event}")  # 陶芸家がろくろを回す。粘土が壺になる。窯に入れる。入れるのは、陶芸家
        elif _ALSO.match(event) or main and not _ALIVE.search(main) and _BY_HAND.search(event):
            told.append(event)
        else:
            told.append(f"{main}が{event}" if main else event)
        single = main if main and _ALIVE.search(main) and not _EVERYONE.search(main) else single
        if main and _HUMAN.search(main):
            people.append(main)
        elif found and _HUMAN.search(found[1]):
            people.append(found[1])
    return told


def scenes(prompt, most=None):
    """prompt を、続けて起きる出来事ごとの指示に分ける。1 つなら、書かれたままを返す。

    most は、数だけが要るときの上限。そこまで見つけたら、残りの文は読まない。長い文を貼っても、画面を待たせない。"""
    said = []

    def hide(found):  # 台詞の中の句読点で、場面を分けない
        said.append(found[0])
        return chr(_HELD + len(said) - 1)
    text = _QUOTED.sub(hide, prompt)
    english = not re.search("[ぁ-んァ-ヶ一-龥]", prompt)
    if re.match(r"\s*[1１][.．)）]", text):
        text = _NUMBERED.sub("\n", text)
    text = _BULLET.sub("", _HEADING.sub("\n" + _PART, text))
    if not english:
        text = scene_partner.spell_out(scene_ask.plain(text))
        text = scene_look.settle(scene_look.call(_FILLER.sub("", _BREAK.sub("。", text))))
        text = re.sub(r"(?<=[ぁ-んァ-ヶー一-龥])がね、", "が、", text)
        text = re.sub(r"(^|[。、\n\x01])([^、。\n]{0,12}[^、。\nるたいすだ])が、", r"\1\2が", text)  # 猫が、海辺を歩く
    while (cut := _FIGURES.sub("", text)) != text:  # 終わりに書かれた秒数と fps は、もう読んである
        text = cut
    days = len(set(re.findall(rf"(?:^|[。\n\x01])\s?({_TIMES})(?=、)", text))) > 1
    events, whole, hero = [], [], ""
    montage = False
    read, worded = {}, {}  # 同じ行を何千も貼った文で、同じ行を読み直して待たせない
    for sentence in _SENTENCE.split(text):
        part, sentence = _PART in sentence, sentence.replace(_PART, "")
        if english:
            title, sentence = False, _FIGURES.sub("", sentence).strip()
            if (asked := _ASKED.sub("", sentence)) != sentence and not _english_subject(asked):  # Make a video of a cat. The cat runs.
                sentence = "" if len(re.findall(rf"\b{re.escape(asked.split()[-1])}\b", text, re.I)) > 1 else asked
            else:
                sentence = asked
        else:
            sentence = sentence.strip()
            if not part and len(sentence) < 300 and (sentence, montage) not in worded:
                worded[sentence, montage] = _listed(sentence, montage)
            if listed := not part and worded.get((sentence, montage)):
                events += listed[0]
                whole += listed[1]
                continue
            montage = bool(_MONTAGE.search(_MAKE_IT.sub("", _ORDER.sub("", sentence))))
            sentence = re.sub(r"(?:の)?(?<![0-9０-９])[0-9０-９]{1,6}\s?秒(?=(?:CM|ＣＭ|コマーシャル|PV|MV)$)", "の", sentence)
            if sentence not in worded:
                worded[sentence] = _wording(sentence)
            sentence, title = worded[sentence]
            if not events and not hero and (whose := _GROWS.match(sentence)) and _ALIVE.search(whose[1]) and "を" not in whose[1]:
                title = True  # カフェで働く女性の一日。続く場面の主役で、これだけの画面は無い
        if not sentence:
            continue
        if (sentence, title) not in read:
            read[sentence, title] = ([], [sentence]) if title else _sentence(sentence, english, days)
        made, around = read[sentence, title]
        if not made and not title and not english and _CLOSE.match(sentence):
            made, around = [_PART + sentence], []
        if part and not made and not title and not _WHOLE_MOVIE.search(sentence):
            made, around = [_PART + sentence], []
        if not events and not made and not hero and len(around) == 1 and not english:  # 美しい少女。花畑を歩く。侍は強い。刀を抜く
            if title and _COOKING.match(around[0]):  # 料理動画。玉ねぎを切る。人が書かれていないと、場面ごとに別の人の手になる
                hero, around = "料理人", []
            elif (whose := _GROWS.match(around[0])) and _ALIVE.search(whose[1]) and "を" not in whose[1]:  # 赤ちゃんの成長の動画
                hero, around = whose[1], []
            elif (match := re.fullmatch("([^、。]{2,6})の(?:試合|勝負|対決|決勝戦?)", around[0])) and match[1] in _MATCH:
                hero = _MATCH[match[1]]
            elif _ALIVE.search(around[0]) and not re.search("[をがは、]", around[0]):
                hero, around = around[0], []
            elif (found := _SUBJECT.match(around[0])) and _ALIVE.search(found[1]) and not _WHOLE_MOVIE.search(around[0]):
                hero = found[1]
        events += made
        whole += around
        if most and len(events) >= most:
            break
    if len(events) < 2:
        return folk_tales.scenes(re.sub("[\U000f0000-\U0010ffff]", lambda found: said[ord(found[0]) - _HELD] if ord(found[0]) - _HELD < len(said) else "", text).replace(_PART, "")) or [prompt]
    by_season = all(re.match(rf"{_PART}(?:{_TIMES})の", event) for event in events)  # 夏の海を、秋の場面に持ち越さない
    told = _with_subjects(events, english, hero)
    if not english:
        told = scene_look.carry(scene_partner.add(told))
    told = [(", " if english else "、").join([event, *whole]) for event in (told if by_season else scene_place.carry(told, whole, english))]
    return [re.sub("[\U000f0000-\U0010ffff]", lambda found: said[ord(found[0]) - _HELD] if ord(found[0]) - _HELD < len(said) else found[0], event) for event in told]
