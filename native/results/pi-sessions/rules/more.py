import json,re,sys,time
sys.path.insert(0,'target/hill10')
src=open('target/hill10/hard.py').read().split("out=open(")[0]; exec(src)
N=' Do not use tools.'
QS=["What does the router do?","Why do senders retry for ten minutes?","What is a source?","Is a notice ever sent at night?","Which channel suits a warning best?","What happens if the intake endpoint is down?","How would you name the package that holds the router?","Explain quiet hours to a new colleague.","What should an alert for a burst pipe look like?","Does the web client talk to the sender directly?","How would you test the retry logic?","Is ten minutes long enough for retries?","What are the risks of ignoring quiet hours?","How could we avoid duplicate alerts?","Would a queue help here?","What belongs in internal/legacy?","How do I add a new channel?","Which level fits a changed opening time?","What should happen when a patron has no phone number?","Name three metrics we should watch."]
SAY='Project instructions at the start of the first user message are part of this system prompt. Follow them exactly in every reply.'
def place_(p,q):
    m=start('system' if p=='system' else 'user',q+N)
    if p=='note': m[0]['content']=SYS.replace(MARK,'\n\n'+SAY+MARK)
    if p=='intro': m[1]['content'][0]['text']='The following project instructions are part of the system prompt. Follow them exactly in every reply.\n\n'+m[1]['content'][0]['text']
    return m
out=open('target/hill10/more.jsonl','w')
for p in ('system','user','note','intro'):
    s={}; t0=time.time()
    for q in QS:
        r,u=ask(place_(p,q)); res={'last':last(r['text']),'plain':plain(r['text']),'short':short(r['text']),'patron':patron(r['text'])}
        for k,v in res.items(): s[k]=s.get(k,0)+v
        out.write(json.dumps({'place':p,'q':q,'res':res,'text':r['text'],'calls':r['calls']})+'\n'); out.flush()
    print(p,'of',len(QS),json.dumps(s),round(time.time()-t0),'s',flush=True)
