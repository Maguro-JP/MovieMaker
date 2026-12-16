"""雨宿りの作例。6カットの作画と手足の動きを再生成する。"""
from math import sin, cos, pi
from pathlib import Path
import random
import subprocess
import sys
from PySide6.QtCore import QPointF as P, QRectF as R, Qt
from PySide6.QtGui import QColor as C, QImage, QPainter, QPainterPath, QPen, QRadialGradient
from moviemaker.pipeline import find_ffmpeg

root = Path(__file__).resolve().parent
bg = QImage(str(root/"alley.png"))
ink = "#101326"
fur = "#1b2037"
rim = "#88cfd4"
warm = "#ffbb70"
gold = "#ffdc6b"
coat = "#b8383c"
skin = "#f4bb98"
rng = random.Random(12)
drops = [(rng.random()*1060, rng.random()*640, rng.uniform(.3,1)) for _ in range(380)]


def oval(x,y,a,b,color):
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(C(color))
    p.drawEllipse(P(x,y),a,b)


def curve(color, width, *args):
    path = QPainterPath(P(*args[:2]))
    for i in range(2,len(args),6):
        path.cubicTo(*args[i:i+6])
    p.setPen(QPen(C(color),width,Qt.PenStyle.SolidLine,Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)


def shape(color,*points):
    path=QPainterPath(P(*points[0]))
    for point in points[1:]:
        if len(point)==2:
            path.lineTo(*point)
        else:
            path.cubicTo(*point)
    path.closeSubpath()
    p.fillPath(path,C(color))


def glow(x,y,radius,color):
    g=QRadialGradient(P(x,y),radius)
    g.setColorAt(0,C(color))
    g.setColorAt(1,C("transparent"))
    p.fillRect(R(x-radius,y-radius,radius*2,radius*2),g)


def cat(x,y,scale,t,walk,look,front=False):
    p.save()
    p.translate(x,y)
    p.scale(scale,scale)
    beat=t*2*pi*1.22
    oval(0,0,78,8,"#81071420")
    curve(ink,13,-37,-47,-107,-41,-90,-110+13*sin(t*3),-116+9*cos(t*3),-91)
    curve("#537986",2,-42,-52,-110,-46,-85,-113+13*sin(t*3),-116+9*cos(t*3),-97)
    for j in (1,0):
        color=ink if j else fur
        for k in (-1,1):
            a=beat+j*pi+k*1.45
            u=k*33+j*5
            xf=u+walk*20*cos(a)
            yf=-4-walk*13*max(0,sin(a))
            curve(color,13,u,-49,u-k*16,-29,xf-7,yf-17,xf,yf)
            oval(xf+4,yf,10,4,color)
    p.translate(0,2*sin(2*beat)*walk)
    shape(fur,(-48,-49),(-58,-88,5,-65,35,-75),(72,-70,46,-27,30,-31),(-15,-49,-46,-20,-48,-49))
    curve("#74919e",2,-46,-60,-35,-82,7,-66,33,-74)
    oval(35,-57,21,26,fur)
    p.translate(44,-79+sin(t*3)*1.4)
    p.rotate(-look*20+2*sin(t*2))
    shape(ink,(-30,-7),(-30,-37),(-11,-24),(12,-25),(30,-39),(29,-8),(39,30,-31,33,-30,-7))
    shape("#394058",(-27,-29),(-16,-21),(-27,-14))
    shape("#805365",(26,-30),(17,-23),(26,-16))
    curve(rim,1.4,-30,-6,-30,-15,-31,-24,-30,-36)
    curve("#729eb0",1,-26,-33,-17,-28,-14,-23,-11,-24)
    curve("#8db5bb",1,-11,-24,-3,-27,6,-27,12,-25)
    a=0 if front else 9
    blink=max(.08,min(1,abs(t%3.4-1.8)*12))
    for side in (-1,1):
        u=a+side*11
        oval(u,-3,5.8,6*blink,gold)
        oval(u+1,-3,2.7,5.6*blink,ink)
        oval(u+2,-5,1.5,1.6*blink,"white")
        for dy in (-2,2):
            curve("#a8a2a5",.55,a+side*8,6+dy,a+side*16,5+dy,a+side*24,4+dy*2,a+side*32,7+dy*2)
    shape("#d88992",(a-3,3),(a+3,3),(a,6))
    curve(coat,4,-22,16,-13,22,8,23,20,17)
    oval(5,22,4,4,warm)
    oval(6,21,1.5,1.5,"white")
    p.restore()


def girl(x,y,s,t,bend):
    p.save()
    p.translate(x,y)
    p.scale(s,s)
    oval(2,0,70,9,"#8506161e")
    for u in (-24,21):
        curve("#2d2740",21,u,-119,u-18*bend,-70,u,-55,u,-9)
        oval(u-6,-7,20,9,"#421f34")
        curve("#be6248",2,u-24,-3,u-18,-1,u,-2,u+7,-3)
    p.translate(0,48*bend+sin(t*2)*2)
    p.rotate(-13*bend)
    shape("#7b233c",(-38,-200),(33,-200),(57,-92),(-54,-92))
    shape(coat,(-32,-212),(34,-192),(46,-105),(11,-96),(-42,-112))
    curve("#fa8160",3,-22,-189,-27,-147,-30,-129,-34,-114)
    for v in (-170,-149,-128):
        oval(-14,v,3,3,warm)
    curve("#e95c48",20,-29,-183,-42,-163,-48,-136,-60-19*bend,-135+22*bend)
    oval(-62-19*bend,-132+22*bend,9,11,skin)
    p.save()
    p.translate(34,-156)
    p.rotate(5-17*bend+2*sin(t))
    curve("#e5b484",4,0,-204,0,-124,0,-65,0,12)
    curve("#793349",6,0,8,1,37,-20,22,-19,16)
    for i,col in enumerate(("#9a2444","#d93a47","#ff6951","#e54348","#a32744")):
        left=i*60-150
        right=left+60
        shape(col,(0,-205),(left*.73,-196,left*.95,-166,left,-132),
              (left+19,-144,right-19,-144,right,-132),(right*.95,-166,right*.73,-196,0,-205))
        curve("#ffa36b",1.6,left,-132,left*.95,-166,left*.73,-196,0,-205)
    oval(0,-207,4,7,"#633047")
    p.restore()
    curve("#85273a",22,24,-185,40,-177,50,-165,34,-154)
    oval(35,-155,10,11,skin)
    p.translate(-8,-239)
    p.rotate(-10-8*bend)
    oval(4,0,51,58,ink)
    shape("#242039",(-42,-24),(-56,7,-49,34,-59,58),(46,49),(61,4),(22,-15))
    oval(-8,4,39,44,skin)
    shape(ink,(-49,-3),(-50,-73,45,-70,51,-5),(54,50),(33,48),(21,10),(-2,-17),(-19,-2),(-17,-19),(-37,1))
    curve("#655270",3,-39,-25,-21,-48,12,-49,30,-32)
    for u in (-33,-7):
        h=max(.08,min(1,abs(t%4-2.65)*10))
        oval(u,9,4,7*h,"#492c36")
        oval(u-1,7,1.6,1.5*h,"white")
        oval(u-2,20,7,3,"#f09a88")
    curve("#ab534d",1.5,-26,30,-21,33,-18,33,-14,30)
    curve("#ffc568",13,-36,45,-21,59,7,56,29,45)
    p.restore()


def draw(index, frame):
    global p
    img=QImage(960,540,QImage.Format.Format_RGB888)
    p=QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    t=frame/24
    u=t/5
    a=u*u*(3-2*u)
    size,dx,dy=[(1+.11*a,0,0),(1.65,-300*a+142,-105),(1.85,100,-60),
                (1.35,-75,55),(1.3,-90*a,-20),(1.24-.21*a,0,0)][index]
    p.drawImage(R(480-480*size+dx,270-270*size+dy,960*size,540*size),bg)
    p.fillRect(img.rect(),C("#48223555"))
    glow(485,310,370,"#576ccad2")
    glow(90,185,265,"#40ffc05d")
    for j,(rx,ry,s) in enumerate(drops[:82]):
        b=(t*2*s+j*.73)%1
        p.setOpacity(.38*(1-b))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(C("#9ad9fc"),.9))
        p.drawEllipse(P(rx,342+ry*.31),b*28,b*4.3)
    p.setOpacity(1)
    if index==0:
        cat(-70+u*462,419,1,t,1,0)
    elif index==1:
        cat(305+u*200,433,2.35,t+.25,1,0)
    elif index==2:
        cat(170,804,5,t,0,a,True)
    elif index==3:
        girl(550,795,2.08,t,.5*a)
    elif index==4:
        girl(708,450,1.13,t,.25+.72*a)
        cat(55+440*(1-(1-u)**1.45),455,1.42,t,min(1,(1-u)*4),a)
    else:
        p.save()
        p.translate(510,410)
        p.scale(size,size)
        girl(87,0,1,t,.98)
        cat(-76,0,1.12,t,0,1)
        p.restore()
    for j,(rx,ry,s) in enumerate(drops):
        x=(rx-t*120*s)%1080-45
        y=(ry+t*(400+450*s))%620-40
        p.setPen(QPen(C(197,231,255,int(116*s)),s*1.35))
        p.drawLine(P(x,y),P(x-4*s,y+27*s))
    if index==0 or index==5:
        opacity = max(0,1-t*1.6) if index==0 else max(0,t-4)
        p.fillRect(img.rect(),C(7,12,26,int(255*opacity)))
    p.end()
    return img


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(parents=True,exist_ok=True)
    for i in range(6):
        draw(i,66).save(str(dest/f"shot{i}.png"))
        if "--boards" in sys.argv:
            continue
        args=[find_ffmpeg(),"-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x540",
              "-framerate","24","-i","-","-c:v","libx264","-preset","veryfast","-crf","17",
              "-pix_fmt","yuv420p",str(dest/f"shot{i}.mp4")]
        with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
            for frame in range(120):
                image=draw(i,frame)
                proc.stdin.write(image.constBits().tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("動画の作成に失敗しました")
