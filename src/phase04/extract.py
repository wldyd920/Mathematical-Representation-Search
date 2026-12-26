"""Check pre-annotated numerical rows against exact PDF text and local headers."""
import re
from annotations import ACON,V1,MISH,MISH_STATS,SWISH,SAT,SAT_MODELS,GATE,GLU,LINEAR,NORM,BLOCKS
from papers import TMP,PAPERS,pdfplumber,save,fetch


def require(ok,*info):
    if not ok:
        raise ValueError(info)


def extract():
    cells,records = [],{}
    for paper,blocks in BLOCKS.items():
        version = PAPERS[paper][0]
        with pdfplumber.open(TMP/(paper+".pdf")) as doc:
            for pg,lo,hi,table,header in blocks:
                rows = doc.pages[pg-1].extract_text(x_tolerance=1).splitlines()
                block = "\n".join(rows[lo:hi+1])
                require(header in block,paper,table,header)
                for num in table.split("/"):
                    require(re.search(r"Table "+num+r"[:.]",block),paper,num)
                def line(i,label):
                    require(lo<=i<=hi and rows[i].startswith(label),paper,i,label,rows[i])
                    return rows[i][len(label):].strip()
                def cell(i,row,col,found,expected,spread="",info="",t=table):
                    require(found==expected,paper,pg,i,row,col,found,expected)
                    key = (paper,t,row,col)
                    require(key not in records,key)
                    rec = dict(cell=f"C{len(cells)+1:04}",paper=paper,version=version,page=pg,table=t,
                               pdf_line0=i,row=row,column=col,reported=found,spread=spread,
                               auxiliary=info,source=f"https://arxiv.org/pdf/{version}#page={pg}")
                    records[key] = rec
                    cells.append(rec)
                if paper=="swish":
                    for i,name,expected in SWISH:
                        vals = line(i,name).replace(name,"").split()
                        require(len(vals)==6,i)
                        for j,col in enumerate(["ResNet","WRN","DenseNet"]*2):
                            cell(i,name,col,vals[j],expected.split()[j],t=str(4+j//3))
                if paper=="mish" and table=="1":
                    for i,name,expected,std in MISH_STATS:
                        vals = line(i,name).split()
                        score = vals[-3].removesuffix("%")
                        require(vals[-1]==std,i)
                        cell(i,name,"mean accuracy",score,expected,std)
                if paper=="mish" and table=="2":
                    for i,(model,expected) in enumerate(MISH,29):
                        vals = re.findall(r"(\d+\.\d+)%",line(i,model))
                        require(len(vals)==3,i)
                        for j,col in enumerate(["Mish","ReLU"]):
                            cell(i,model,col,vals[j*2],expected.split()[j])
                if paper=="glu":
                    for i,name,expected in GLU:
                        short,sd,long = re.findall(r"\d+\.\d+",line(i,"FFN"+name))
                        require(sd==expected.split()[1],i)
                        cell(i,name,"65536",short,expected.split()[0],sd)
                        cell(i,name,"524288",long,expected.split()[2])
                if paper.startswith("acon"):
                    for j,(model,expected) in enumerate(ACON):
                        i = (4 if paper=="acon" else 13)+j*2
                        vals = line(i,model).split()
                        if paper=="acon_old":
                            expected = V1.get(j,expected)
                        require(vals==expected.split(),model,vals,expected)
                        for a,col in enumerate(["ReLU","meta-ACON"]):
                            cell(i,model,col,vals[3*a+2],expected.split()[3*a+2],
                                 info="FLOPs="+vals[3*a]+" params="+vals[3*a+1])
                if paper=="sat":
                    require("does not converge" in block and all(m in rows[24] for m in SAT_MODELS),table)
                    for i,name,expected in SAT:
                        vals = re.findall(r"(-|\d+\.\d+)(?: ± (\d+\.\d+))?",line(i,name))
                        require(len(vals)==6,i,vals)
                        for j,model in enumerate(SAT_MODELS):
                            value,spread = vals[j]
                            cell(i,name,model,value,expected.split()[j],spread)
                if paper=="gate":
                    for i,name,depth,expected in GATE:
                        size,params,score,pm,sd = line(i,name).split()[-5:]
                        require(size==str(depth) and pm=="±",i)
                        cell(i,name+" "+size,"perplexity",score,expected,sd,"params_M="+params)
                if paper=="linear":
                    require("MSE MAE "*3+"MSE MAE" in block and "†" in block,table)
                    for i,name,expected in LINEAR:
                        vals = line(i,name).split()
                        require(len(vals)==8,i)
                        for j,dataset in enumerate(["ETTh1","ETTm1","ETTh2","ETTm2"]):
                            cell(i,name,dataset+" MSE",vals[2*j],expected.split()[j])
                if paper=="norm":
                    require("RevIN (w/o α,β) RevIN" in block and
                            "Standard BP Normalized BP Standard BP Normalized BP" in block,table)
                    for d,dataset in enumerate(["Electricity","Solar","Traffic"]):
                        start = (38 if table=="1" else lo+3)+d*5
                        require(rows[start+2]==dataset,dataset)
                        expected = NORM["6" if table=="1" else table][d].split()
                        for j,lh in enumerate(["168-24","504-24","504-168","504-504"]):
                            i = start+[0,1,3,4][j]
                            vals = line(i,lh).split()
                            require(len(vals)==6,i)
                            for h,col in enumerate(["Standard BP","Normalized BP"]):
                                cell(i,dataset+" "+lh,"w/o affine "+col,vals[2+h],expected[2*j+h])
    return cells


if __name__=="__main__":
    fetch()
    results = extract()
    save("cells",results)
    print(len(results),"selected PDF cells matched")
