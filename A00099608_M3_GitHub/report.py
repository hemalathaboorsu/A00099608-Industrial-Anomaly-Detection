"""Regenerate the five-page report from recorded application measurements."""
from pathlib import Path
import json, textwrap
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import simpleSplit,ImageReader
ROOT=Path(__file__).resolve().parent
W,H=A4
L=41; R=W-L; BW=R-L
dark='#112F3C'; green='#006D60'; slate='#3B5260'; soft='#E9F5F2'; grey='#F0F4F6'; amber='#92460F'
reg='Helvetica'; bold='Helvetica-Bold'; mono='Courier'
def build(data,output):
    pdf=canvas.Canvas(str(output),pagesize=A4)
    pdf.setTitle('Industrial anomaly detection and defect localisation | Milestone 03')
    pdf.setAuthor('A00099608')
    def box(x,y,w,h,col):
        pdf.setFillColor(HexColor(col));pdf.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def txt(x,y,s,size=10.6,font=reg,col=dark,right=False):
        if right:x-=stringWidth(s,font,size)
        if x+stringWidth(s,font,size)>R+1: print('Check text width',s)
        pdf.setFont(font,size);pdf.setFillColor(HexColor(col));pdf.drawString(x,H-y,s)
    def par(y,s,sz=10.6,leading=14.5,x=L,w=BW,col=slate):
        for line in simpleSplit(s,reg,sz,w):
            txt(x,y,line,sz,reg,col);y+=leading
        return y
    def head(n,title,section):
        box(0,0,W,5,green)
        txt(L,32,'DEEP LEARNING APPLICATIONS     /     MILESTONE 03',9,bold,green)
        txt(R,32,'A00099608',9,bold,dark,True)
        txt(L,70,title,23,bold)
        txt(L,91,section,10,bold,green)
        box(L,802,BW,.7,'#B7CFD0')
        txt(L,820,'PatchScope    /    Industrial anomaly detection and defect localisation',9,reg,slate)
        txt(R,820,f'{n}   /   5',9,bold,green,True)
    def sec(y,s):txt(L,y,s,13.5,bold)
    def cap(y,s):txt(L,y,s,9.2,bold,green)
    def table(y,widths,head,rows,step=24,font=9.7):
        widths=widths+[BW-sum(widths)]
        for i,row in enumerate([head]+rows):
            box(L,y,BW,step-0.6,dark if not i else (grey if i%2 else '#F9FBFB'))
            x=L
            for j, (value,width) in enumerate(zip(row,widths)):
                face=bold if i==0 or j==0 else reg
                if stringWidth(str(value),face,font)>width-11:print('Column width',value)
                txt(x+6,y+step*.5+3.2,str(value),font,face,'#FFFFFF' if i==0 else dark)
                x+=width
            y+=step
        return y
    def listing(y,lines):
        box(L,y,BW,18+len(lines)*13,dark)
        for i,line in enumerate(lines):txt(L+10,y+16+i*13,line,9.2,mono,'#FAFFFE')
    def call(y,h,title,body,warn=False):
        col=amber if warn else green
        box(L,y,BW,h,'#FFF3E5' if warn else soft);box(L,y,3,h,col)
        txt(L+11,y+16,title,10.2,bold,col)
        end=par(y+32,body,10.1,13.3,L+11,BW-22,dark)
        if end-10>y+h:print('Check note',title)
    def photo(y,file,w=BW):
        img=ImageReader(str(ROOT/'evidence'/file));a,b=img.getSize()
        pdf.drawImage(img,L,H-y-w*b/a,w,w*b/a,mask='auto')
    def link(y,title,url):
        txt(L,y,title,9.25,reg,green)
        pdf.linkURL(url,(L,H-y-3,L+stringWidth(title,reg,9.25),H-y+9),relative=0)
    d=data
    ext=d['external']
    head(1,'Industrial anomaly detection','01    /    Exporting a frozen PatchCore detector for local inspection')
    par(119,'I developed PatchScope to flag unusual regions on bottles, capsules and hazelnuts. The operator selects a product category before uploading a photograph. The detector compares visual features with normal examples for that category and highlights areas for inspection. The prototype supports human review.')
    sec(189,'Rebuilding the selected model')
    par(210,'My Milestone 2 notebook saved detector states but did not package the frozen encoder separately. I used a Colab-compatible export notebook to refit the selected configuration on a local CPU using the same training source, image hashes, seed 42 and split procedure [1, 2]. I verified the three source files by checksum. The official test images and masks remained untouched.')
    par(278,'Of 819 normal images, 572 supplied the memory banks, 121 set category thresholds and 126 formed paired validation examples with 126 synthetic anomalies. The refit reproduced all three thresholds to four decimals and the recorded macro image AUROC of 0.9553 on synthetic validation. This checks consistency at the reported precision. It does not establish real-defect performance.')
    sec(356,'Deployment files')
    cap(377,'Table 1. Files written by notebooks/M3_Export.ipynb and their roles')
    table(389,[156],['File','Contents and purpose'],[
    ['models/backbone.pt','Frozen ResNet-18 stem and residual blocks through layer 3.'],
    ['models/detector.pt','32 channel indices and three banks of 768 x 32 patch features.'],
    ['models/config.json','Labels, transforms, thresholds, reference scores, counts and hashes.'],
    ['evidence/reference.json','Notebook scores, probabilities, decisions and input fingerprints.'],
    ['private_probes/','Three validation PNGs used locally for parity and excluded from Git.']],24,9.4)
    par(555,'Table 1 separates inference files from testing evidence. The export cell below writes the two PyTorch states, records their fingerprints and serialises the configuration. The full notebook also writes the three reference rows and packages the files as M3_Model_Export.zip.')
    listing(604,["torch.save(teacher.state_dict(),bundle/'models/backbone.pt')",
    "torch.save(dict(channels=CHANNELS.cpu(),banks=banks),bundle/'models/detector.pt')",
    "for f in ('backbone.pt','detector.pt'):",
    "    config[f]=digest(bundle/'models'/f)",
    "(bundle/'models/config.json').write_text(json.dumps(config,indent=2))"])
    call(710,71,'Offline loading','The application constructs ResNet-18 with weights=None and loads the saved tensors on CPU. It checks both file digests and sets the encoder to evaluation mode. The running application needs neither a Colab session nor a download of pretrained weights.')
    pdf.showPage()
    head(2,'Application design and input','02    /    From a browser upload to a category-specific memory bank')
    par(118,'Figure 1 follows one upload. The browser passes two fields to Flask. The server returns a JSON response with the predicted label, distances, reference probabilities and an encoded heatmap. It keeps the uploaded photograph in memory only.')
    width=(BW-60)/4
    for j,(a,b) in enumerate([('Browser','File + category'),('Flask route','POST /predict'),('Inference','inference.py'),('Model','Frozen PatchCore')]):
        x=L+j*(width+20)
        box(x,166,width,54,dark if j==3 else soft)
        for line,v,sz,f in [(187,a,11,bold),(204,b,9.2,reg)]:
            txt(x+(width-stringWidth(v,f,sz))/2,line,v,sz,f,'#FFFFFF' if j==3 else dark)
        if j<3:
            x+=width+3; pdf.setStrokeColor(HexColor(green));pdf.setLineWidth(1.4)
            for u,v in [(0,0),(9,-4),(9,4)]:pdf.line(x+u,H-193+v,x+14,H-193)
    cap(238,'Figure 1. The Flask route validates the upload before the inference module invokes the model.')
    par(264,'The browser previews the selected file. In app.py, the route checks the file extension and request size. The inference module checks the category, decodes the actual file and rejects unsupported formats or oversized images. Figure 2 shows the hazelnut reference selected before inspection.')
    photo(320,'input.png')
    cap(703,'Figure 2. Browser input for the external hazelnut photograph by Horst Frank [6].')
    par(729,'I use separate banks because a normal feature in one product may be unusual in another. Selecting the wrong reference can produce a plausible but misleading result. I therefore require the operator to check the category and clear the previous result whenever the image or category changes.')
    pdf.showPage()
    head(3,'Prediction and localisation','03    /    Interpreting a flag and its confidence')
    par(118,'I resize each RGB input to 160 x 160 using bilinear interpolation and apply ImageNet normalisation. I align the layer 2 and 3 features, select 32 channels and pool 3 x 3 neighbourhoods. My reduced PatchCore implementation [3] uses the largest nearest-bank distance across the 20 x 20 grid, without reweighting.')
    photo(169,'result.png')
    cap(551,'Figure 3. The external hazelnut triggers a flag. The strongest response is near the lower-right border.')
    sec(581,'What the score means')
    par(602,'In Figure 3, 1.4615 exceeds the hazelnut threshold of 0.8131. I use a strict greater-than rule at the 95th percentile of normal calibration distances. None of the 58 hazelnut calibration scores reached this distance, so the empirical upper-tail probability is zero. This finite reference sample cannot rule out a normal product.')
    par(668,'The heatmap interpolates the patch distances and rescales each image separately. The bright response near the background suggests sensitivity to framing or contrast. A warm region alone cannot confirm damage. The distance calculation uses the original grid, before rendering.')
    call(719,66,'Why the screen shows 85.1% proxy confidence','Among the 47 hazelnut flags on paired synthetic validation, 40 were altered images. I report 40/47 for this decision group. The artificial 50% anomaly prevalence and unfamiliar background limit its use for real inspections.',True)
    pdf.showPage()
    head(4,'Application testing','04    /    Numerical agreement, external photographs and recovery')
    par(119,'I compared the notebook against multipart requests through the Flask test client. Each input matched its recorded SHA-256 fingerprint. I checked the raw score, the empirical probability of a synthetic anomaly given the category and decision (p), the normal upper-tail probability and the label.')
    cap(174,'Table 2. Notebook and Flask output on identical held-out probes, rounded to three decimals')
    table(186,[88,69,63,71,58,69],['Probe','NB score','App score','NB p','App p','Both tails','Parity'],
        [[r['app']['category'].title(),f"{r['reference']['score']:.3f}",f"{r['app']['score']:.3f}",f"{r['reference']['p_proxy']:.3f}",f"{r['app']['p_proxy']:.3f}",f"{r['app']['tail']:.3f}",'Pass' if r['passed'] else 'Fail'] for r in d['parity']])
    par(305,'Table 2 shows agreement for all three normal decisions. For a normal decision the displayed confidence is 1 - p. As p is a group frequency, two different distances can give the same value. The separate raw-score check tests the numerical inference path. The proxy frequencies reuse development data and have no independent probability calibration.')
    call(376,70,'A missed defect despite agreement','The capsule contained an artificial local alteration. Both systems returned Normal because 0.5656 fell below 0.6231. The operator would miss that alteration by accepting the label alone. The two systems agree even when the detector is wrong.',True)
    sec(475,'Three photographs outside MVTec AD')
    cap(495,'Table 3. External images [4-6] with unknown defect status, using the original decision thresholds')
    table(506,[94,77,77,144],['Input','Distance','Threshold','Decision','Proxy confidence'],
      [[x['file'],f"{x['score']:.4f}",f"{x['threshold']:.4f}",x['decision'],f"{100*x['confidence']:.1f}%"] for x in ext])
    par(624,'All three photographs in Table 3 exceeded the largest normal calibration score for their category. Changes in lighting, background, scale or product appearance could explain these flags. With no verified defect labels I cannot calculate external accuracy. A follow-up would compare the same item under controlled and varied capture conditions.')
    sec(703,'Invalid input and recovery')
    photo(715,'error.png',300)
    cap(754,'Figure 4. The browser displays the response to bad.txt (HTTP 400).')
    par(773,'A subsequent image succeeded (HTTP 200). Additional checks rejected empty and corrupt images, an invalid category and an oversized request (HTTP 413).',10,12)
    pdf.showPage()
    head(5,'CPU timing and reproduction','05    /    Local performance, installation and evidence')
    label='Laptop CPU' if d['laptop'] else 'Workspace CPU'
    cap(120,'Table 4. '+label+' timing for examples/capsule.jpg, batch size one, three CPU threads')
    table(132,[157,130],['First timed prediction','Median of 15','Mean of 15'],
        [[f"{d['single_ms']:.2f} ms",f"{d['median_ms']:.2f} ms",f"{d['mean_ms']:.2f} ms"]],26)
    par(205,'Hardware and runtime: '+d['cpu']+' / '+d['system']+' / Python '+d['python']+' / PyTorch '+d['torch']+'.',10,13)
    par(239,'For Table 4 I used a loaded model and three warm-up requests before timing 15 individual predictions with perf_counter. The measurement includes image decoding, resizing, feature extraction, nearest-neighbour search, score calculation and map interpolation. It excludes startup, transfer, overlay encoding and browser rendering. Hardware and background load affect latency.')
    if not d['laptop']:
        call(302,55,'Laptop measurement pending','The recorded run used the workspace CPU. Run 03_LAPTOP_REPORT.cmd on the demonstration laptop to replace Table 4 with a local measurement and regenerate this PDF.',True)
    else:
        call(302,55,'Laptop measurement record','The local test script saved all 15 timings and the parity results in evidence/laptop.json. The interface figures show the original browser run with the same model configuration.')
    sec(385,'Run on Windows')
    par(405,'From the extracted project directory containing app.py, use 64-bit Python 3.11 and run these commands in PowerShell. The initial installation requires a connection. After installation the app runs offline.',10.4,13.8)
    listing(444,[r'py -3.11 -m venv .venv',r'.\.venv\Scripts\python.exe -m pip install -r requirements.txt',r'.\.venv\Scripts\python.exe app.py'])
    par(522,'Open http://127.0.0.1:5000 and choose the category matching an image in examples. Select Inspect image. Stop the server with Ctrl+C. For a local parity and timing run, use the following command with the private validation probes from the export.',10.2,13.5)
    listing(564,[r'.\.venv\Scripts\python.exe laptop.py'])
    sec(618,'Sources and image credits')
    link(639,'[1] Bergmann et al. (2021). The MVTec Anomaly Detection Dataset. IJCV 129, 1038-1059.','https://doi.org/10.1007/s11263-020-01400-4')
    link(655,'[2] MVTec Software GmbH. MVTec AD. CC BY-NC-SA 4.0. Training mirror by TheoM55.','https://www.mvtec.com/research-teaching/datasets/mvtec-ad')
    link(671,'[3] Roth et al. (2022). Towards Total Recall in Industrial Anomaly Detection. CVPR.','https://arxiv.org/abs/2106.08265')
    link(687,'[4] Jessephu. Close view of a bottle. Wikimedia Commons. CC0 1.0.','https://commons.wikimedia.org/wiki/File:Close_view_of_a_bottle.jpg')
    link(703,'[5] Ola Rönnerup. Kapsel beredningsform. Wikimedia Commons. Copyrighted free use.','https://commons.wikimedia.org/wiki/File:Kapsel_beredningsform.jpg')
    link(719,'[6] Horst Frank. Single hazelnut. Wikimedia Commons. CC BY-SA 4.0.','https://commons.wikimedia.org/wiki/File:Single_hazelnut.jpg')
    link(738,'The resized hazelnut and heatmap adaptation in Figures 2-3 retain CC BY-SA 4.0. Licence terms.','https://creativecommons.org/licenses/by-sa/4.0/')
    link(754,'Training source and split metadata on Hugging Face.','https://huggingface.co/datasets/TheoM55/mvtec_all_objects_split')
    if (ROOT/'github_url.txt').is_file():
        url=(ROOT/'github_url.txt').read_text(encoding='utf-8-sig').strip()
        if url.startswith('https://github.com/'):link(778,'Open project repository on GitHub',url)
    pdf.showPage();pdf.save()

if __name__=='__main__':
    build(json.loads((ROOT/'evidence/run.json').read_text()),ROOT/'A00099608_Milestone3.pdf')
