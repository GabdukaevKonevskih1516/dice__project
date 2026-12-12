import cv2 as c, numpy as np, csv, json, time, argparse, pathlib, base64, urllib.request

c.setNumThreads(1)
# Русские названия методов и столбцов отчётов.
METHODS = {'convolution': 'Свёртка', 'binary': 'Бинаризация', 'orb': 'Ключевые точки (ORB)'}
HEADERS = {'image': 'Фотография', 'method': 'Метод', 'detections': 'Обнаружено костей', 'ms': 'Время, мс', 'reference_count': 'Костей по эталону', 'matched': 'Совпавшие рамки', 'matched_known': 'Совпавшие рамки с известным значением', 'recognized': 'Распознано значений', 'correct': 'Верно', 'accuracy_matched': 'Точность среди распознанных', 'recognition_coverage': 'Доля распознанных', 'reference_known': 'Известные значения по эталону', 'value': 'Распознанное число', 'mean_ms': 'Среднее время, мс', 'precision_detection': 'Точность детектирования', 'recall_detection': 'Полнота детектирования', 'end_to_end_accuracy': 'Сквозная точность'}

# Путь к папке проекта и создание каталога результатов.
P=pathlib.Path(__file__).parent
OUT=P/'results'; OUT.mkdir(exist_ok=True)
# Чтение изображения, в том числе из пути с кириллицей.
def read(p):
    im=c.imdecode(np.fromfile(p,np.uint8),1)
    if im is None: raise ValueError(f'Не удалось прочитать изображение: {p}')
    h,w=im.shape[:2]
    scale=min(1800/w,1350/h)
    nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
    resized=c.resize(im,(nw,nh),interpolation=c.INTER_AREA)
    canvas=np.full((1350,1800,3),114,dtype=np.uint8)
    x=(1800-nw)//2; y=(1350-nh)//2
    canvas[y:y+nh,x:x+nw]=resized
    return canvas
# Сохранение обработанного изображения.
def save(p,im): c.imencode('.jpg',im)[1].tofile(p)
# Получение эталонной разметки через локальную нейросеть Ollama.
def vlm(im,model):
    h,w=im.shape[:2]; prompt=f'Image size {w}x{h}. Locate every individual polyhedral die. Return JSON object with key dice, array of objects with box [x1,y1,x2,y2] in PIXELS of this image enclosing whole die, and value (integer visible on uppermost face, or null if unreadable). Ignore side face numbers. Do not invent values. No prose.'
    data={'model':model,'stream':False,'format':'json','messages':[{'role':'user','content':prompt,'images':[base64.b64encode(c.imencode('.jpg',im)[1]).decode()]}], 'options':{'temperature':0}}
    with urllib.request.urlopen(urllib.request.Request('http://localhost:11434/api/chat',json.dumps(data).encode(),{'Content-Type':'application/json'}),timeout=600) as r: return json.loads(json.load(r)['message']['content'])['dice']
# Поиск областей интереса: выделение костей по цвету и яркости.
def regions(im, debug=None):
    hsv=c.cvtColor(im,c.COLOR_BGR2HSV); H,S,V=c.split(hsv)
    h,w=S.shape
    # Цветовое отличие от коричневого картона, без правила «любая тень = кость».
    L,A,B=c.split(c.cvtColor(im,c.COLOR_BGR2LAB)); bg=c.resize(c.GaussianBlur(c.resize(L,(450,338)),(0,0),6),(w,h)).astype(float)
    raw=(((S>35)&(H>35))|((B<130)&(L<bg+18))|((L<bg-45)&(V<95))).astype('uint8')*255
    raw[:int(h*.12)]=0; raw[int(h*.98):]=0; raw[:,:int(w*.15)]=0; raw[:,int(w*.83):]=0
    m=c.morphologyEx(raw,c.MORPH_CLOSE,c.getStructuringElement(c.MORPH_ELLIPSE,(7,7)))
    m=c.morphologyEx(m,c.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=c.findContours(m,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)
    filled=np.zeros_like(m)
    for q in contours:
        if c.contourArea(q)>650: c.drawContours(filled,[q],-1,255,-1)
    dist=c.distanceTransform(filled,c.DIST_L2,5)
    # Локальные максимумы расстояния разделяют соприкасающиеся кости.
    dil=c.dilate(dist,np.ones((25,25),np.uint8))
    peaks=((dist>=dil-0.01)&(dist>12)).astype('uint8')
    n,lab,stats,cent=c.connectedComponentsWithStats(peaks)
    centers=[]
    for x,y in cent[1:]:
        x,y=int(round(x)),int(round(y)); centers.append((x,y,float(dist[y,x])))
    centers.sort(key=lambda t:-t[2]); chosen=[]
    for x,y,r in centers:
        if all((x-X)**2+(y-Y)**2>48**2 for X,Y,R in chosen): chosen.append((x,y,r))
    markers=np.zeros_like(m,dtype=np.int32); markers[filled==0]=1
    for i,(x,y,r) in enumerate(chosen,2): c.circle(markers,(x,y),max(3,int(r*.45)),i,-1)
    # Разделение по геометрии маски, а не по бликам внутри кубиков.
    topo=c.cvtColor(np.uint8(255-c.normalize(dist,None,0,255,c.NORM_MINMAX)),c.COLOR_GRAY2BGR)
    c.watershed(topo,markers)
    watershed_boundary=(markers==-1).copy()
    # Перераспределяем пиксели внутри каждой связной области по ближайшему центру.
    _, components=c.connectedComponents(filled)
    for component in np.unique(components)[1:]:
        yy,xx=np.where(components==component)
        seeds=[(i,x,y) for i,(x,y,r) in enumerate(chosen,2) if components[y,x]==component]
        if not seeds: continue
        d=np.stack([(xx-x)**2+(yy-y)**2 for i,x,y in seeds]); nearest=np.argmin(d,axis=0)
        markers[yy,xx]=np.array([i for i,x,y in seeds])[nearest]
    boxes=[]; overlay=im.copy()
    for i,(x,y,r) in enumerate(chosen,2):
        yy,xx=np.where((markers==i)&(filled>0))
        if len(xx)<650: continue
        # Ограничиваем влияние тонких перемычек и теней.
        sel=(abs(xx-x)<55)&(abs(yy-y)<55); xx=xx[sel]; yy=yy[sel]
        if len(xx)<650: continue
        x1,y1,x2,y2=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
        if 28<x2-x1<115 and 28<y2-y1<115:
            pad=4; boxes.append([max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad)])
        c.circle(overlay,(x,y),4,(0,255,255),-1)
    if debug is not None:
        debug.update(raw=raw,mask=filled,distance=c.applyColorMap(c.normalize(dist,None,0,255,c.NORM_MINMAX).astype('uint8'),c.COLORMAP_TURBO),seeds=overlay)
        ws=im.copy(); ws[watershed_boundary]=(0,0,255); debug['watershed']=ws
        final=im.copy(); boundaries=(markers>1)&((markers!=np.roll(markers,1,axis=0))|(markers!=np.roll(markers,1,axis=1))); final[boundaries]=(0,255,255); debug['segments']=final
    return sorted(boxes,key=lambda b:(b[1],b[0]))
# Приведение изображения к единому размеру 48 × 48.
def norm(g):
    return c.resize(g,(64,64))
# Выделение светлых надписей (белых и золотистых) на темной поверхности.
def binary(g):
    # Малое ядро сохраняет тонкие штрихи цифр и меньше захватывает блики на ребрах.
    smooth=c.GaussianBlur(g,(3,3),0)
    top=c.morphologyEx(smooth,c.MORPH_TOPHAT,c.getStructuringElement(c.MORPH_ELLIPSE,(7,7)))
    otsu,_=c.threshold(top,0,255,c.THRESH_BINARY+c.THRESH_OTSU)
    return c.threshold(top,max(7,int(otsu*.75)),255,c.THRESH_BINARY)[1]

def digit_mask(g):
    # Берем центральную группу компонентов: она обычно соответствует числу верхней грани.
    b=binary(g); n,lab,stats,cent=c.connectedComponentsWithStats(b)
    candidates=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        cx,cy=cent[i]; d=np.hypot(cx-31.5,cy-31.5)
        if 4<=area<=600 and 2<=h<=44 and 2<=w<=44 and d<22:
            candidates.append((i,d,area,cx,cy))
    mask=np.zeros_like(b)
    if not candidates:return mask
    i,d,area,cx,cy=min(candidates,key=lambda t:t[1]-.12*np.sqrt(t[2]))
    mask[lab==i]=255
    # Объединяем раздельные части двузначного числа, не захватывая дальние боковые надписи.
    for j,d2,a2,x2,y2 in candidates:
        if j!=i and np.hypot(x2-cx,y2-cy)<16:
            mask[lab==j]=255
    return mask

def canonical(mask):
    pts = c.findNonZero(mask)
    if pts is None: return np.zeros((64, 64), np.uint8)
    x, y, w, h = c.boundingRect(pts); k = 42 / max(w, h)
    a = c.resize(mask[y:y+h, x:x+w], (max(1, round(w * k)), max(1, round(h * k))), interpolation=c.INTER_AREA)
    out = np.zeros((64, 64), np.uint8); yy = (64 - a.shape[0]) // 2; xx = (64 - a.shape[1]) // 2
    out[yy:yy+a.shape[0], xx:xx+a.shape[1]] = a
    return c.GaussianBlur(out, (7, 7), 1.5)




def features(mask):
    # HOG устойчивее сырых 16x16 пикселей и моментов Ху на маленьких бинарных масках.
    return HOG.compute(mask).flatten()

# ORB настраивается на мелкие штрихи цифр, а не на текстуру всего кубика.
orb=c.ORB_create(nfeatures=200,edgeThreshold=3,patchSize=15,fastThreshold=3)
matcher=c.BFMatcher(c.NORM_HAMMING,crossCheck=True)
HOG=c.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)

def desc(g):
    return orb.detectAndCompute(g,None)[1]

def gray(im,b):
    x,y,X,Y=map(int,b); a=c.cvtColor(im[y:Y,x:X],c.COLOR_BGR2GRAY)
    if not a.size:return None
    hh,ww=a.shape
    return c.resize(a[hh//12:hh-hh//12,ww//12:ww-ww//12],(64,64))

# Создание банка реальных шаблонов из калибровочных фотографий.
def bank():
    out=[]; seen=set()
    path=P/'calibration.json'
    if path.exists():
        for name,items in json.loads(path.read_text(encoding='utf8')).items():
            image_path=P/'images'/name
            if not image_path.exists():continue
            im=read(image_path)
            for t in items:
                if t.get('value') is None:continue
                g=gray(im,t['box'])
                if g is None:continue
                mask=canonical(digit_mask(g))
                if c.countNonZero(mask)<8:continue
                out.append((int(t['value']),mask,features(mask),desc(mask)))
                seen.add(int(t['value']))
    # Не подменяем отсутствующие реальные образцы синтетическим шрифтом:
    # такой шаблон создавал ложные совпадения на декоративных цифрах кубиков.
    if not out:raise RuntimeError('Не найдены шаблоны. Проверьте calibration.json и папку images.')
    return out



def prepare_templates(templates):
    global TEMPLATE_MATRIX, TEMPLATE_VALUES, BINARY_MATRIX, BINARY_VALUES, CLASSES
    conv_rows, conv_values, binary_rows, binary_values = [], [], [], []
    for value, mask, _, _ in templates:
        # Оставляем шаг 15 градусов, но нормализуем HOG-векторы для косинусного сходства
        for angle in range(0, 360, 15):
            rotated = c.warpAffine(mask, c.getRotationMatrix2D((31.5, 31.5), angle, 1), (64, 64))
            a = rotated.astype(np.float32).ravel(); a -= a.mean(); a /= max(np.linalg.norm(a), 1)
            conv_rows.append(a); conv_values.append(value)
            h_vec = HOG.compute(rotated).flatten().astype(np.float32)
            h_vec /= max(np.linalg.norm(h_vec), 1e-6)
            binary_rows.append(h_vec); binary_values.append(value)
    TEMPLATE_MATRIX = np.stack(conv_rows).astype(np.float32)
    TEMPLATE_VALUES = np.asarray(conv_values)
    BINARY_MATRIX = np.stack(binary_rows).astype(np.float32)
    BINARY_VALUES = np.asarray(binary_values)
    CLASSES = np.unique(np.asarray([t[0] for t in templates]))


def predict(g, templates, method):
    mask = canonical(digit_mask(g))
    if c.countNonZero(mask) < 8: return None
    if method == 'convolution':
        a = mask.astype(np.float32).ravel(); a -= a.mean(); a /= max(np.linalg.norm(a), 1)
        scores = TEMPLATE_MATRIX @ a
        class_scores = np.array([scores[TEMPLATE_VALUES == v].max() for v in CLASSES])
        order = np.argsort(class_scores); best = class_scores[order[-1]]
        margin = best - class_scores[order[-2]] if len(order) > 1 else best
        return int(CLASSES[order[-1]]) if best >= 0.55 and margin >= 0.03 else None
    if method == 'binary':
        f = HOG.compute(mask).flatten().astype(np.float32)
        f /= max(np.linalg.norm(f), 1e-6)
        scores = BINARY_MATRIX @ f
        class_scores = np.array([scores[BINARY_VALUES == v].max() for v in CLASSES])
        order = np.argsort(class_scores); best = class_scores[order[-1]]
        margin = best - class_scores[order[-2]] if len(order) > 1 else best
        return int(CLASSES[order[-1]]) if best >= 0.65 and margin >= 0.02 else None
    if method == 'orb':
        d = desc(mask)
        if d is None or len(d) < 2: return None
        class_scores = []
        for value in CLASSES:
            best = 0.0
            for template_value, _, __, td in templates:
                if template_value != value or td is None: continue
                good = [m for m in matcher.match(d, td) if m.distance < 52]
                if len(good) >= 1:
                    score = sum(1 - m.distance / 64 for m in good) / max(len(d), len(td), 1)
                    best = max(best, score)
            class_scores.append(best)
        order = np.argsort(class_scores); best = class_scores[order[-1]]
        margin = best - class_scores[order[-2]] if len(order) > 1 else best
        return int(CLASSES[order[-1]]) if best >= 0.06 and margin >= 0.002 else None
    return None

# Расчёт IoU — отношения площади пересечения рамок к площади объединения.
def iou(a,b):
    x=max(a[0],b[0]);y=max(a[1],b[1]);X=min(a[2],b[2]);Y=min(a[3],b[3]); i=max(0,X-x)*max(0,Y-y); return i/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)

# def recognition_box(im,b,size=74):
#     h,w=im.shape[:2]; half=size//2
#     cx=(int(b[0])+int(b[2]))//2; cy=(int(b[1])+int(b[3]))//2
#     x1=max(0,min(w-size,cx-half)); y1=max(0,min(h-size,cy-half))
#     return [x1,y1,x1+size,y1+size]

def recognition_box(im, b):
    h, w = im.shape[:2]
    bw, bh = int(b[2]) - int(b[0]), int(b[3]) - int(b[1])
    # Вырезаем центральные 68% от реального размера кубика, чтобы отсечь боковые грани
    size = max(44, min(72, int(round(max(bw, bh) * 0.78))))
    half = size // 2
    cx = (int(b[0]) + int(b[2])) // 2; cy = (int(b[1]) + int(b[3])) // 2
    x1 = max(0, min(w - size, cx - half)); y1 = max(0, min(h - size, cy - half))
    return [x1, y1, x1 + size, y1 + size]

# Основной цикл обработки фотографий и сравнения методов.
def run(args):
    files=sorted(p for p in (P/'images').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}); gtpath=P/'labels.json' if args.label else P/args.reference; gt=json.loads(gtpath.read_text(encoding='utf8')) if gtpath.exists() else {}
    if not args.label and not args.include_calibration and (P/'calibration.json').exists():
        excluded=set(json.loads((P/'calibration.json').read_text(encoding='utf8')))
        files=[p for p in files if p.name not in excluded]
    if args.limit: files=files[:args.limit]
    if not files: raise SystemExit('Нет фотографий в папке images')
    # В режиме разметки сохраняем ответы нейросети в labels.json.
    if args.label:
        for p in files:
            if p.name not in gt:
                gt[p.name]=vlm(read(p),args.model); gtpath.write_text(json.dumps(gt,indent=2),encoding='utf8'); print('Эталонная разметка:',p.name,flush=True)
        return
    # Подготавливаем шаблоны один раз перед измерением скорости.
    templates=bank(); prepare_templates(templates); rows=[]; details=[]
    for p in files:
        im=read(p); start=time.perf_counter(); boxes=regions(im); roi_boxes=[recognition_box(im,b) for b in boxes]; crops=[gray(im,b) for b in roi_boxes]; roi_ms=(time.perf_counter()-start)*1000
        # Промежуточные стадии не входят в измеряемое время.
        debug={}; regions(im,debug); folder=OUT/'intermediate'/p.stem; folder.mkdir(parents=True,exist_ok=True)
        for name,stage in debug.items(): c.imencode('.png',stage)[1].tofile(folder/(name+'.png'))
        det=im.copy()
        for i,b in enumerate(boxes,1):
            x,y,X,Y=b; c.rectangle(det,(x,y),(X,Y),(0,255,0),2); c.putText(det,str(i),(x,y-3),0,.55,(0,255,0),2)
        c.imencode('.png',det)[1].tofile(folder/'boxes.png')
        # Сетка: исходный ROI, grayscale, бинаризация, маска цифр, ORB.
        tiles=[]; feature_rows=[]
        for i,(b,rb,g) in enumerate(zip(boxes,roi_boxes,crops),1):
            if g is None: continue
            x,y,X,Y=rb; roi=c.resize(im[y:Y,x:X],(96,96)); mask=digit_mask(g)
            n, labs, stats, cents=c.connectedComponentsWithStats(mask)
            hu=c.HuMoments(c.moments(mask)).flatten()
            contours,hierarchy=c.findContours(mask,c.RETR_CCOMP,c.CHAIN_APPROX_SIMPLE)
            holes=int(np.sum(hierarchy[0,:,3]>=0)) if hierarchy is not None else 0
            feature_rows.append([i,int(c.countNonZero(mask)),n-1,holes,*hu])
            kp=orb.detect(mask,None); key=c.drawKeypoints(g,kp,None,color=(0,255,0),flags=c.DRAW_MATCHES_FLAGS_DEFAULT)
            views=[roi]+[c.cvtColor(c.resize(v,(96,96),interpolation=c.INTER_NEAREST),c.COLOR_GRAY2BGR) for v in (g,binary(g),mask)]+[c.resize(key,(96,96))]
            tile=np.hstack(views); tile=c.copyMakeBorder(tile,22,3,3,3,c.BORDER_CONSTANT,value=(35,35,35)); c.putText(tile,f'ROI {i}: original / gray / binary / digits / ORB',(5,15),0,.42,(255,255,255),1); tiles.append(tile)
        with (folder/'morphology.csv').open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.writer(f,delimiter=';'); wr.writerow(['ROI','Foreground pixels','Components','Holes',*[f'Hu{i}' for i in range(1,8)]]); wr.writerows(feature_rows)
        if tiles:
            if len(tiles)%2: tiles.append(np.zeros_like(tiles[0]))
            grid=np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]); c.imencode('.png',grid)[1].tofile(folder/'binary_grid.png')
        if p.name in gt:
            ref=im.copy()
            for t in gt[p.name]:
                x,y,X,Y=t['box']; c.rectangle(ref,(x,y),(X,Y),(255,180,0),2); c.putText(ref,str(t.get('value','?')),(x,y-4),0,.65,(255,180,0),2)
            c.imencode('.png',ref)[1].tofile(folder/'reference.png')
        # Запускаем каждый метод на одинаковых областях интереса.
        for method in ['convolution','binary','orb']:
            start=time.perf_counter(); pred=[predict(g,templates,method) if g is not None else None for g in crops]
            elapsed=(time.perf_counter()-start)*1000+roi_ms; annotated=im.copy(); truth=gt.get(p.name); used=set()
            correct=matched=known=recognized=0
            for b,v in zip(boxes,pred):
                ok=None
                if truth is not None:
                    choices=[(iou(b,t['box']),j,t) for j,t in enumerate(truth) if j not in used]
                    score,j,t=max(choices,default=(0,-1,None),key=lambda x:x[0])
                    if score>=.5:
                        used.add(j); matched+=1
                        if t.get('value') is not None:
                            known+=1
                            if v is not None:
                                recognized+=1; ok=(v==t['value']); correct+=int(ok)
                color=(0,190,0) if ok is True else (0,0,255) if ok is False else (0,190,255)
                x,y,X,Y=b; c.rectangle(annotated,(x,y),(X,Y),color,2)
                c.putText(annotated,(str(v) if v is not None else '?'),(x,max(15,y-4)),0,.6,color,2)
                details.append([p.name,method,*b,v,ok])
            if truth is not None:
                for j,t in enumerate(truth):
                    if j not in used:
                        x,y,X,Y=map(int,t['box']); c.rectangle(annotated,(x,y),(X,Y),(255,0,255),2)
                        c.putText(annotated,'MISS',(x,y-4),0,.55,(255,0,255),2)
            folder=OUT/method; folder.mkdir(exist_ok=True); save(folder/(p.stem+'.jpg'),annotated)
            rows.append([p.name,method,len(boxes),round(elapsed,2),len(truth) if truth is not None else '',matched if truth is not None else '',known if truth is not None else '',recognized if truth is not None else '',correct if truth is not None else '',round(correct/recognized,4) if recognized else '',round(recognized/known,4) if known else '',sum(t.get('value') is not None for t in truth) if truth is not None else ''])
        print('Обработано:', p.name, flush=True)
    # Записываем подробные результаты в CSV-файлы.
    for name,header,data in [
        ('metrics.csv',['image','method','detections','ms','reference_count','matched','matched_known','recognized','correct','accuracy_matched','recognition_coverage','reference_known'],rows),
        ('predictions.csv',['image','method','x1','y1','x2','y2','value','correct'],details)
    ]:
        with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
            wr=csv.writer(f,delimiter=';'); wr.writerow([HEADERS.get(k,k) for k in header])
            wr.writerows([[METHODS.get(v,v) if isinstance(v,str) else ('Да' if v else 'Нет') if isinstance(v,bool) else v for v in row] for row in data])
    with (OUT/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f,delimiter=';')
        wr.writerow([HEADERS[k] for k in ['method','mean_ms','detections','precision_detection','recall_detection','accuracy_matched','recognition_coverage','end_to_end_accuracy']])
        print('\nИТОГОВОЕ СРАВНЕНИЕ МЕТОДОВ')
        if not any(r[4] != '' for r in rows): print('Эталонная разметка отсутствует. Точность не рассчитана.')
        for m in ['convolution','binary','orb']:
            rr=[r for r in rows if r[1]==m]; ev=[r for r in rr if r[4]!='']
            div=lambda a,b:round(a/b,4) if b else ''
            wr.writerow([METHODS[m],round(np.mean([r[3] for r in rr]),2),sum(r[2] for r in rr),
                         div(sum(r[5] for r in ev),sum(r[2] for r in ev)),
                         div(sum(r[5] for r in ev),sum(r[4] for r in ev)),
                         div(sum(r[8] for r in ev),sum(r[7] for r in ev)),
                         div(sum(r[7] for r in ev),sum(r[6] for r in ev)),
                         div(sum(r[8] for r in ev),sum(r[11] for r in ev))])
        for m in ['convolution','binary','orb']:
            rr=[r for r in rows if r[1]==m]; ev=[r for r in rr if r[4]!='']
            recognized=sum(r[7] for r in ev); correct=sum(r[8] for r in ev); known=sum(r[6] for r in ev)
            acc=f'{100*correct/recognized:.2f}%' if recognized else 'нет данных'
            coverage=f'{100*recognized/known:.2f}%' if known else 'нет данных'
            e2e=f'{100*correct/sum(r[11] for r in ev):.2f}%' if ev and sum(r[11] for r in ev) else 'нет данных'
            print(f'{METHODS[m]}: {np.mean([r[3] for r in rr]):.2f} мс; точность среди распознанных: {acc}; доля распознанных: {coverage}; сквозная точность: {e2e}')
        print('Результаты сохранены в папке results.')

# Параметры запуска программы из терминала.
if __name__=='__main__':
    ap = argparse.ArgumentParser(description='Распознавание чисел на игральных костях')
    ap.add_argument('--include-calibration', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='Количество фотографий для обработки (0 — все)')
    ap.add_argument('--label', action='store_true', help='Получить эталонную разметку через VLM')
    ap.add_argument('--reference', default='labels_visual.json', help='Файл эталона; labels.json для локальной VLM')
    ap.add_argument('--model', default='qwen2.5vl:7b', help='Название модели Ollama')
    run(ap.parse_args())