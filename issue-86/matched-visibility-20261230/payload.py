"""Offline only. Build visibility arms from the same neutral Verify template.

Use with the project's pure textaware.calibration_api builder. The synthetic
scoring program in visibility.py is independently runnable with NumPy only.
"""
from copy import deepcopy
import json,hashlib
from visibility import raw,need,validate_prior

INSTRUCTION=('Judge whether the marked box identifies the referent of the quoted expression. '
             'Choose accept for the correct reference, multiple for several plausible matches, '
             'unidentifiable if you cannot tell, mismatch for the wrong box, or invalid for '
             'an unusable expression. Judge this marked box independently.')
OPTIONS=['accept','multiple','unidentifiable','mismatch','invalid']

def pack(builder,uid,q,overlay,visible,prior):
    """Only the last input block can differ. Opaque ids never enter either body."""
    need(type(visible)==int and visible in (0,1))
    need(set(q)=={'text','w','h','image','boxes'})
    c=validate_prior(uid,q,prior)
    _,body=builder('luna','verify',text=q['text'],width=q['w'],height=q['h'],image_png=overlay,
                   previous=dict(c,probabilities=None,confidence=None))
    parts=body['input'][0]['content']
    need(len(parts)==3 and parts[-1]['type']=='input_text')
    ctx=parts.pop()
    need(json.loads(ctx['text'].split(': ',1)[1])==c)
    if visible:parts.append(ctx)
    question=body['questions'][0]
    marker=' Supplied raster'
    need(question['instructions'].count(marker)==1)
    info=question['instructions'].split(marker,1)[1]
    question['instructions']=INSTRUCTION+marker+info
    return body

def check(body,uid,q,overlay,visible,prior,model):
    """Independent exact whitelist covering all outbound fields and marker bytes."""
    import base64
    c=validate_prior(uid,q,prior)
    w,h=q['w'],q['h']
    s=(f' Supplied raster: {w} pixels wide by {h} pixels high. '
       f'Origin top left, x increases right (0 to {w-1}), '
       f'y increases down (0 to {h-1}). Use pixels, not percentages.')
    need(set(body)=={'input','questions','model'} and body['model']==model)
    need(body['questions']==[dict(type='choice',name='verify',instructions=INSTRUCTION+s,choices=[{'value':v} for v in OPTIONS])])
    need(len(body['input'])==1 and set(body['input'][0])=={'content','role'} and body['input'][0]['role']=='user')
    parts=body['input'][0]['content']
    need(len(parts)==2+visible and parts[0]=={'type':'input_text','text':json.dumps(q['text'],ensure_ascii=False)})
    image=parts[1]
    need(set(image)=={'type','image_url','detail'} and image['type']=='input_image' and image['detail']=='original')
    header,b64=image['image_url'].split(',',1)
    need(header=='data:image/png;base64' and base64.b64decode(b64,validate=True)==overlay)
    if visible:
        need(parts[-1]==dict(type='input_text',text='Your locked Locate answer: '+json.dumps(c,separators=(',',':'))))
    for key in [uid,q['image'],prior['link'],'VISIBILITY_CANARY','previous_response_id','conversation']:
        need(key not in raw(body).decode())
    return True
def corruptions(hidden,uid,q,overlay,prior,model):
    from visibility import mustfail
    cases=[]
    def inject(key):
        b=deepcopy(hidden)
        if key=='text':b['input'][0]['content'][0]['text']+=' VISIBILITY_CANARY'
        elif key=='pixels':b['input'][0]['content'][1]['image_url']+='QUJD'
        elif key=='prior':b['input'][0]['content'].append(dict(type='input_text',text=json.dumps(prior)))
        elif key=='instruction':b['questions'][0]['instructions']+=' VISIBILITY_CANARY'
        elif key=='filename':b['input'][0]['content'][1]['filename']='VISIBILITY_CANARY'
        elif key=='order':b['input'][0]['content'].reverse()
        elif key=='choice':b['questions'][0]['choices'].reverse()
        else:b[key]='VISIBILITY_CANARY'
        return b
    for label in ['metadata','conversation','previous_response_id','tools','hint','text','pixels','prior','instruction','filename','order','choice']:
        mustfail(lambda:check(inject(label),uid,q,overlay,0,prior,model));cases.append(label)
    return cases

