"""訳に紛れた「私」と「あなた」を、画面に映る人に直す。

日本語の指示は、相手を書かないことが多い（先生が褒める）。翻訳モデルは、そこに me や you を補う（The teacher praises me）。
撮っている人は画面にいないので、生成モデルには、だれに向けた動きなのかが伝わらない。someone にすると、相手も映る。"""
import re

_SPOKEN = re.compile("私|僕|俺|わたし|ぼく|おれ|あなた|君|きみ|お前|自分|我々|我ら|マイ|こちら|カメラ|「|『|\"|“")
_LATIN = re.compile(r"(?<![A-Za-z])(?:I|me|my|you|your|we|us|our)(?![A-Za-z])", re.I)
_ME = r"(?:me|you|us)"
_GIVEN = re.compile(rf"\b(gives?|gave|giving|hands?|handed|handing|brings?|brought|offers?|offered|sends?|sent|throws?|threw) {_ME} (?=(?:a|an|the|some|his|her|their|its|[a-z]+s)\b)([^,.;]+?)(?=$|[,.;]| (?:and|in|on|at|while|with)\b)", re.I)
_LOOKED = re.compile(rf"\b(look(?:s|ed|ing)?|star(?:es?|ed|ing)|smil(?:es?|ed|ing)|glar(?:es?|ed|ing)|wav(?:es?|ed|ing)|wink(?:s|ed|ing)?|laugh(?:s|ed|ing)?) (at|to) {_ME}\b", re.I)
_SEEN = re.compile(r"(?<=[a-z]) (?:that )?(?:I|we|you) (?:can see|could see|saw|see)(?= (?:from|through|in|on|at)\b)")
_WHILE = re.compile(r"\bas (?:I|we|you) (swim|walk|run|fall|fly|climb|go)\b")
_ING = {"swim": "swimming", "run": "running"}


def shown(source, translated):
    """source の訳 translated から、書かれていない「私」と「あなた」を外す。source に話し手や相手が書いてあれば、触らない。"""
    if _SPOKEN.search(source) or _LATIN.search(source):
        return translated
    text = re.sub(r"^(The two|Both) of (?:us|you)\b", "Two people", translated)
    text = _GIVEN.sub(r"\1 \2 to someone", text)
    text = _LOOKED.sub(r"\1 \2 the camera", text)
    text = _SEEN.sub(" seen", text)
    text = re.sub(r"^((?:The|An?) (?:[a-z]+ ){0,2}[a-z]+) (?:that )?(?:I|we|you) (painted|drawn|written|baked|cooked|folded|knitted)\b", r"\1 \2", text)
    text = _WHILE.sub(lambda found: "while " + _ING.get(found[1], found[1] + "ing"), text)
    text = re.sub(rf"\b(wait(?:s|ed|ing)?|com(?:es?|ing)|came) for {_ME}\b", lambda found: found[1] + ("" if found[1][0] == "w" else " closer"), text)
    text = re.sub(r"\b([Aa]) (friend|brother|sister|relative) of (?:mine|yours|ours)\b", r"\1 \2", text)
    text = re.sub(r"\band (?:I|we|you) (?:couldn't|can't|could not|cannot)\b", "and can't", text)
    text = re.sub(r"\band (?:I'm|we're|you're) ", "and ", text)
    text = re.sub(r"\bWhen (?:I|we|you) wake up\b", "After waking up", text)
    text = re.sub(r"\bWhen (?:I|we|you) open\b", "When someone opens", text)
    if re.search("直し|修理|触[っるり]|さわ[っるり]", source):
        text = re.sub(rf"\b(fix(?:es|ed|ing)?|repair(?:s|ed|ing)?|touch(?:es|ed|ing)?) {_ME}\b", r"\1 it", text)
    text = re.sub(rf"(?<=[a-z] )(?<!do )(?<!don't )(?<!did )(?<!can )(?<!if )(?<!that )(?<!what )(?<!how )(?<!when )(?<!are ){_ME}(?=$|[,.;]| (?!are\b|can\b|will\b|have\b|see\b|were\b|do\b|could\b|get\b|go\b)[a-z])", "someone", text)
    text = re.sub(r"(?<=[a-z] )(?:our|your)(?= [a-z])", "the", text)
    return re.sub(r"^(?:Our|Your)(?= [a-z])", "The", text)
