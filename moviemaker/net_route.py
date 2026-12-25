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
- 宛先に IPv6 と IPv4 の両方があるときは、少しずらして両方へつなぎ、先につながった方を使う（connect）。
- Windows の利用者の名前で通る中継サーバーと、Python が確かめられない証明書のときだけ、Windows の curl に
  取らせる（CurlStream）。どちらも、Python だけでは越えられない。
"""
from contextlib import suppress
from email.parser import BytesParser
from email.policy import HTTP as HTTP_POLICY
import http.client
import io
from itertools import chain, zip_longest
import os
import re
import selectors
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

CERTIFICATES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "PIP_CERT")
PROXIES = ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "PIP_PROXY")
MODEL_HOST = "huggingface.co"
ASK_LIMIT = 30  # Windows の答えを待つ秒数。自動構成スクリプトの置き場が返事をしない PC で、待ち続けない
RETRY_SECONDS = 600  # 無くても作れるモデルに届かなかったことを、覚えておく秒数。つながったあとに、また試せるように区切る
WINDOWS = os.name == "nt"
_REFUSED_CERTIFICATE = re.compile(r"CERTIFICATE_VERIFY_FAILED|certificate verify failed|\[X509", re.IGNORECASE)
_NEEDS_LOGIN = re.compile(r"(?:failed: |response |code )407\b")  # 中継サーバーが、利用者の名前を求めている
CURL_END = 10  # 出力を閉じた curl が、終了コードを返すまで待つ秒数
CONNECT_STAGGER = .3  # 次の宛先へもつなぎ始めるまでの秒数。壊れた IPv6 の返事を、何十秒も待たない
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


_ipv6 = {"last": False, "off": False}  # 直前の通信に IPv6 を選んだか（IPv4 もあるとき）。IPv6 を使わないことにしたか


def leave_ipv6(error):
    """IPv6 でつながったあとに黙ったなら、IPv4 だけで試し直すために True を返す。

    大きい包みだけが IPv6 で届かない回線では、つながった後の、証明書のやり取りで止まる。先につながった方を選ぶだけでは避けられない。
    """
    if not _ipv6["last"] or _ipv6["off"] or "timed out" not in str(error):
        return False
    _ipv6["off"] = True
    return True


def forget_ipv6():
    """IPv4 だけでもつながらなかった。次は、また両方を試す。"""
    _ipv6["off"] = False


def connect(address, timeout=None, source_address=None):
    """socket.create_connection の代わり。宛先が複数あれば、少しずらして順につなぎ、先につながった物を返す。

    create_connection は、1 つの宛先が timeout（30 秒）まで黙るのを待ってから、次を試す。IPv6 の返事だけが届かない回線では、
    IPv6 の宛先の数だけ、1 つのファイルごとに待たされる。
    """
    seconds = timeout if isinstance(timeout, (int, float)) else None
    found = socket.getaddrinfo(*address, 0, socket.SOCK_STREAM)
    both = len({row[0] for row in found}) > 1
    if both and _ipv6["off"]:
        found = [row for row in found if row[0] != socket.AF_INET6]
    _ipv6["last"] = False
    if len(found) < 2 and not both:
        return socket.create_connection(address, timeout, source_address)
    # 種類（IPv6 と IPv4）を交互に試す。Windows が先に返した種類から始める
    first = [row for row in found if row[0] == found[0][0]]
    rest = [row for row in found if row[0] != found[0][0]]
    waiting = [row for row in chain.from_iterable(zip_longest(first, rest)) if row]
    end = None if seconds is None else time.monotonic() + seconds
    error, start_next = None, 0.0
    with selectors.DefaultSelector() as trying:
        try:
            while waiting or trying.get_map():
                now = time.monotonic()
                if end is not None and now >= end:
                    raise TimeoutError("timed out")
                if waiting and (now >= start_next or not trying.get_map()):
                    family, kind, protocol, _, place = waiting.pop(0)
                    start_next = now + CONNECT_STAGGER
                    link = None
                    try:
                        link = socket.socket(family, kind, protocol)
                        link.setblocking(False)
                        if source_address:
                            link.bind(source_address)
                        link.connect_ex(place)  # 断られたことは、下で SO_ERROR から読む
                        trying.register(link, selectors.EVENT_WRITE)
                    except OSError as exc:  # この種類の通信が、PC に無い
                        error = exc
                        if link:
                            link.close()
                        continue
                until = [moment for moment in (start_next if waiting else None, end) if moment is not None]
                for key, _ in trying.select(max(0, min(until) - now) if until else None):
                    link = key.fileobj
                    trying.unregister(link)
                    code = link.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                    if not code:
                        link.settimeout(seconds)
                        _ipv6["last"] = both and link.family == socket.AF_INET6
                        return link
                    error = OSError(code, os.strerror(code))
                    link.close()
                    start_next = 0.0  # 断られたら、待たずに次へ
            raise error
        finally:
            for key in list(trying.get_map().values()):
                key.fileobj.close()


class _Connection(http.client.HTTPSConnection):
    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self._create_connection = connect


class HTTPSHandler(urllib.request.HTTPSHandler):
    """宛先の片方だけが黙る回線でも待たない（connect）、書けない SSLKEYLOGFILE で止まらない（tls_context）通信。"""

    def __init__(self):
        super().__init__(context=tls_context())

    def https_open(self, request):
        return self.do_open(_Connection, request, context=self._context)


def curl_command():
    """Windows に付いている curl の場所。無ければ None。"""
    path = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "curl.exe")
    return [path] if WINDOWS and os.path.isfile(path) else None


class CurlStream(io.RawIOBase):
    """curl に取らせている応答。urllib の応答と同じに読める。転送先へは自分では行かない（行き先を、呼んだ側が確かめる）。

    中継サーバーには、Windows に入っている人の名前で通る（ブラウザーと同じ）。証明書は、Windows の仕組みで確かめる。
    確かめることは止めない。失効の一覧に届かないときだけ、取れる分で確かめる。
    """

    def __init__(self, command, url, headers, proxy, best_effort=False):
        from .ai_movie import external_launch, without_bundle_paths
        env = {name: value for name, value in without_bundle_paths(dict(os.environ)).items()
               if name.upper() not in (*CERTIFICATES, *PROXIES, "SSLKEYLOGFILE")}
        if proxy:
            env["HTTPS_PROXY"] = proxy  # 名前や合言葉を含むことがあるので、引数には書かない
            env.pop("NO_PROXY", None)
            env.pop("no_proxy", None)
        self._url = url
        rest = ["-q", "-sS", "-i", "--globoff", "--http1.1", "--proto", "=https", "--suppress-connect-headers",
                "--connect-timeout", "30", "--speed-limit", "1", "--speed-time", "30"]
        if not proxy:
            rest += ["--noproxy", "*"]
        elif "@" not in proxy:
            rest += ["--proxy-anyauth", "--proxy-user", ":"]
        if best_effort:
            rest.append("--ssl-revoke-best-effort")
        for name, value in headers.items():
            rest += ["-H", f"{name}: {value}"]
        with external_launch():
            self._process = subprocess.Popen([*command, *rest, url], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            self._read_head()
        except BaseException:
            self.close()
            raise

    def _read_head(self):
        while True:
            line = self._process.stdout.readline().decode("latin-1").split(None, 2)
            if len(line) < 2 or not line[1].isdigit():
                # -sS の知らせは 1 行だけなので、読むのを後にしても、curl は止まらない
                raise urllib.error.URLError(self._process.stderr.read().decode("utf-8", "replace").strip() or "curl")
            head = []
            while (row := self._process.stdout.readline()) not in (b"\r\n", b"\n", b""):
                head.append(row)
            self.status = int(line[1])
            self.headers = BytesParser(policy=HTTP_POLICY).parsebytes(b"".join(head))
            if self.status >= 200:
                self.reason = line[2].strip() if len(line) > 2 else ""
                return

    def geturl(self):
        return self._url

    def read(self, size=-1):
        data = self._process.stdout.read(size)
        return self._whole(data) if size < 0 or len(data) < size else data

    def read1(self, size=-1):
        data = self._process.stdout.read1(size)
        return data if data or not size else self._whole(data)

    def _whole(self, data):
        """応答の終わりまで読んだときの、最後の分。途中で切れていれば、urllib の応答と同じ例外にする。

        区切りのある応答（chunked）が途中で切れたことは、curl の終了コードだけが知っている。伝えないと、読む側は
        そこまでで全部だとみなし、モデルではない短い画面と取り違える。
        """
        try:
            code = self._process.wait(CURL_END)
        except subprocess.TimeoutExpired:
            code = None  # 出力を閉じたのに終わらない。全部届いたとは言えない
        if code != 0:
            raise http.client.IncompleteRead(data)
        return data

    def close(self):
        if not self.closed:
            process = self._process
            if process.poll() is None:
                process.kill()
            process.stdout.close()
            process.stderr.close()
            process.wait()
        super().close()


class _Curl:
    """この PC で、curl が要ると分かったこと。アプリを閉じるまで覚える。"""

    def __init__(self, proxy):
        self.proxy, self.best_effort = proxy, False


_curl = None  # curl でつながったときの _Curl


def open_with_curl(url, headers, curl, allowed):
    """curl で url を開き、転送先をたどる。allowed は、行ってよい宛先かを確かめて、だめなら例外を出す関数。"""
    global _curl
    for _ in range(10):
        try:
            stream = CurlStream(curl_command(), url, headers, curl.proxy, curl.best_effort)
        except urllib.error.URLError as exc:
            if curl.best_effort or not re.search(r"0x8009201[23]|CRYPT_E_(NO_REVOCATION_CHECK|REVOCATION_OFFLINE)", str(exc)):
                raise
            curl.best_effort = True
            continue
        _curl = curl
        if stream.status in (301, 302, 303, 307, 308) and stream.headers.get("Location"):
            stream.close()
            url = urllib.parse.urljoin(url, stream.headers["Location"])
            allowed(url)
            continue
        if stream.status >= 400:
            stream.close()
            raise urllib.error.HTTPError(url, stream.status, stream.reason, stream.headers, io.BytesIO())
        return stream
    raise urllib.error.URLError("too many redirects")


def curl_known():
    """前に curl でつながっていれば、その _Curl。"""
    return _curl


def forget_curl():
    """curl でも届かなくなった（会社の回線から離れたなど）。いつものつなぎ方に戻す。"""
    global _curl
    _curl = None


def curl_for(error, proxy):
    """error の失敗を curl で越えられることがあれば、試す _Curl を返す。回線の切断だけのときは、試しても変わらないので None。"""
    return _Curl(proxy) if refusal(error) and curl_command() else None


def refusal(error):
    """回線は通じていて、断られた失敗なら、その種類。"login"（中継サーバーが名前を求めた）か "tls"（証明書）。違えば空。"""
    if isinstance(error, urllib.error.HTTPError):
        return "login" if error.code == 407 else ""
    return "login" if _NEEDS_LOGIN.search(str(error)) else "tls" if cause_of(error) == "tls" else ""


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

    def proxy(self):
        """いまのつなぎ方で使う中継サーバー。直接つなぐなら空。"""
        if "HTTPS_PROXY" in self.way:
            return self.way["HTTPS_PROXY"] or ""
        return "" if urllib.request.proxy_bypass(MODEL_HOST) else urllib.request.getproxies().get("https") or ""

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
