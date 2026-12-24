"""つながらないときに、つなぎ方（中継サーバーと証明書の指定）を替える。

Windows の「自動構成スクリプト」と「設定を自動的に検出する」の答えは、Python も、モデルを取得する部品も読まない。
そのため、ブラウザーではつながる会社や学校の PC で、アプリの通信だけが止まる。消えたソフトが残した中継サーバーや
証明書の指定でも、同じことが起きる。「AI の準備」（gpu_setup）、モデルの取得（video_model_store）、AI 用の Python
（ai_movie と chat）が、ここにある同じ考え方を使う。

- 初めは、いつもどおりにつなぐ。つながったときは何もしないので、今つながっている PC の動きと速さは変わらない。
- つながらないときだけ、残った証明書の指定を外すか、Windows に中継サーバーを聞く。証明書の検証は止めない。
- 替えてつながったときだけ、アプリを閉じるまで覚えておく。だめなら元のつなぎ方に戻る。
- 無くても作れるモデル（超解像）は、配布元がほかのモデルと違う。どのつなぎ方でもだめだったことを数分だけ覚え、
  短編の場面ごとに動かし直さない。ほかのモデルに届いたつなぎ方は、超解像モデルに届かなくても変えない。
- 中継サーバーの名前は、会社の中の名前なので、記録に残さない（hide）。
"""
import os
import re
import ssl
import subprocess
import time
import urllib.parse
import urllib.request

CERTIFICATES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PIP_CERT")
PROXIES = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "PIP_PROXY")
MODEL_HOST = "huggingface.co"
ASK_LIMIT = 30  # Windows の答えを待つ秒数。自動構成スクリプトの置き場が返事をしない PC で、待ち続けない
RETRY_SECONDS = 600  # 無くても作れるモデルに届かなかったことを、覚えておく秒数。つながったあとに、また試せるように区切る
WINDOWS = os.name == "nt"
_REFUSED_CERTIFICATE = re.compile(r"CERTIFICATE_VERIFY_FAILED|certificate verify failed|\[X509", re.IGNORECASE)
_kept = {}  # 替えてつながった、つなぎ方。環境変数の名前と値で、None は「渡さない」
_failed = {}  # 無くても作れるモデルの配布元（source）と、どのつなぎ方でもだめだった時刻


def _now():
    return time.monotonic()


def ask_script(host):
    """Windows に、host へどうつなぐかを聞く PowerShell の文。"""
    return (f"$u = [Uri]'https://{host}/'; $p = [Net.WebRequest]::GetSystemWebProxy(); "
            "if ($p.IsBypassed($u) -or $p.GetProxy($u).Host -eq $u.Host) { 'ROUTE direct' } else { 'ROUTE ' + $p.GetProxy($u).AbsoluteUri }")


def ask_command(host=MODEL_HOST):
    powershell = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return [powershell, "-NoProfile", "-NonInteractive", "-Command", ask_script(host)]


def read_answer(lines, host=MODEL_HOST):
    """ask_command の出力から、使う中継サーバーを読む。直接つなぐなら空、答えが無ければ None。"""
    answer = next((found[1] for text in lines
                   if (found := re.fullmatch(r"ROUTE (direct|https?://\S+)", str(text).strip()))), None)
    if answer is None:
        return None
    # 使う中継サーバーが無いとき、Windows は、聞いた宛先をそのまま答えることがある
    return "" if answer == "direct" or urllib.parse.urlsplit(answer).hostname == host else answer.rstrip("/")


def proxy_name(proxy):
    """記録から伏せる、中継サーバーの名前。どの PC にもある名前は、関係の無い文まで伏せるので除く。"""
    host = urllib.parse.urlsplit(proxy).hostname if proxy else None
    return host if host not in ("proxy", "localhost") else None


def hide(text, name):
    if not name:
        return text
    return re.sub(rf"(?<![\w.-]){re.escape(name)}(?![\w-])", "（中継サーバー）", str(text), flags=re.IGNORECASE)


def is_dead(name, value):
    """これがあると、どの通信も始まらない環境変数か。"""
    name = name.upper()
    if name == "SSLKEYLOGFILE":
        return True  # 通信を調べるソフトが残した指定。書けない場所を指していると、通信が始まらない
    if name not in CERTIFICATES:
        return False
    # 消えたソフトが残した指定
    return not any(os.path.exists(path) for path in (value.split(os.pathsep) if name == "SSL_CERT_DIR" else [value]))


def tls_context():
    """環境変数 SSLKEYLOGFILE を読まない、証明書と名前を確かめる設定。

    ssl.create_default_context は、SSLKEYLOGFILE の指す所に書けないと失敗する。
    """
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    return context


def cause_of(error):
    """通信の失敗（例外）を、証明書の失敗 "tls" か、回線の失敗 "line" に分ける。"""
    return "tls" if _REFUSED_CERTIFICATE.search(str(error)) else "line"


def cause_in(text, code):
    """失敗した子の標準エラーから、原因を "tls" か "line" で返す。通信の失敗でなければ None。"""
    if "Traceback (most recent call last)" not in text:
        return None  # 通信の警告を出したあとに、ほかの理由で終わった
    from .gpu_setup import find_cause
    cause = find_cause(text.splitlines(), code)
    if cause not in ("tls", "network", "proxy"):
        return None
    return "tls" if cause == "tls" or _REFUSED_CERTIFICATE.search(text) else "line"


def ask(check=None):
    """Windows に、モデルの配布元へのつなぎ方を聞き、出力の行を返す。check は、中止されたら例外を出す関数。"""
    from .ai_movie import external_launch, without_bundle_paths
    try:
        with external_launch():
            process = subprocess.Popen(ask_command(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, env=without_bundle_paths(dict(os.environ)),
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        return []
    end = time.monotonic() + ASK_LIMIT
    with process:
        try:
            while time.monotonic() < end:
                if check:
                    check()
                try:
                    return process.communicate(timeout=.2)[0].decode("utf-8", errors="replace").splitlines()
                except subprocess.TimeoutExpired:
                    pass
            return []
        finally:
            if process.poll() is None:
                process.kill()


class Ways:
    """1 回の取得か 1 回の作成で、順に試すつなぎ方。同じつなぎ方は 2 度試さない。

    certificates は、証明書の指定を外すと変わる通信か。アプリの中の取得は、指定があっても Windows の証明書を
    いつも読むので、外しても変わらない。
    """

    def __init__(self, certificates=True):
        self.way = dict(_kept)
        self._tried = [self.way]
        self._certificates = certificates
        self._asked = False
        self._before, self._for = None, ""  # source のために替える前の、ほかのモデルに届いたつなぎ方
        self.may_ask = WINDOWS

    def _take(self, way):
        if way in self._tried:
            return False
        self._tried.append(way)
        self.way = way
        return True

    def known(self, cause):
        """Windows に聞かずに替えられれば、替えて True を返す。"""
        if cause == "tls" and self._certificates:
            left = [name for name, value in os.environ.items() if name.upper() in CERTIFICATES and not is_dead(name, value)]
            if left and self._take({**self.way, **dict.fromkeys(left)}):
                return True
        # 替えた中継サーバーが通れないか、自分の証明書を返したときは、元の中継サーバーに戻す
        return self._take({name: value for name, value in self.way.items() if name.upper() not in PROXIES})

    def must_ask(self, cause):
        """Windows に聞けば、ほかのつなぎ方が分かることがあるか。聞くのは 1 度だけ。"""
        return cause == "line" and self.may_ask and not self._asked

    def answer(self, lines):
        """Windows の答えに合わせて替える。いま使っている物と同じなら、替えずに False を返す。"""
        self._asked = True
        proxy = read_answer(lines)
        if proxy is None:
            return False
        used = "" if urllib.request.proxy_bypass(MODEL_HOST) else (urllib.request.getproxies().get("https") or "").rstrip("/")
        if proxy == used:
            return False
        names = {name for name in os.environ if name.upper() in PROXIES} | set(PROXIES)
        return self._take({**self.way, **dict.fromkeys(names), "HTTPS_PROXY": proxy or None, "HTTP_PROXY": proxy or None})

    def other(self, cause, check=None, source=""):
        """つなぎ方を替えて、もう一度試せるか。答えを待つので、画面のスレッドでは呼ばない。

        source は、つながらなかった配布元のうち、無くても作れるモデルの物の名前。作成に要るモデルの物なら空。
        """
        if source in _failed and _now() - _failed[source] < RETRY_SECONDS:
            return False
        if self._before is not None and source != self._for:
            # source のために替えた先では、作成に要るモデルに届かない。source をあきらめて、元に戻す
            self._give_up_source(self._for)
            return True
        before = self.way
        if self.known(cause) or self.must_ask(cause) and self.answer(ask(check)):
            if source and self._before is None:
                self._before, self._for = before, source
            return True
        if source:
            self._give_up_source(source)
        else:
            self.give_up()
        return False

    def _give_up_source(self, source):
        _failed[source] = _now()
        if self._before is not None:
            self.way, self._before, self._for = self._before, None, ""

    def keep(self):
        """つながった。替えたつなぎ方なら、次からも使う。"""
        global _kept
        if self.way is not self._tried[0]:
            _kept = self.way

    def give_up(self):
        """どれでもつながらなかった。覚えていたつなぎ方も、もう使えないので忘れる。"""
        global _kept
        if self._tried[0]:
            _kept = {}

    def environment(self, env):
        """AI 用の Python に渡す環境変数。どの通信も止める指定は、いつも外す。"""
        dropped = {name.upper() for name in self.way}
        kept = {name: value for name, value in env.items() if name.upper() not in dropped and not is_dead(name, value)}
        kept.update({name: value for name, value in self.way.items() if value is not None})
        return kept

    def handlers(self):
        """urllib の build_opener に足す物。いつもどおりにつなぐなら空。"""
        found = []
        if "HTTPS_PROXY" in self.way:
            proxy = self.way["HTTPS_PROXY"]
            found.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {}))
        if os.environ.get("SSLKEYLOGFILE"):
            try:
                ssl.create_default_context()
            except OSError:
                found.append(urllib.request.HTTPSHandler(context=tls_context()))
        return found

    def hide(self, text):
        for way in self._tried:
            text = hide(text, proxy_name(way.get("HTTPS_PROXY")))
        return text
