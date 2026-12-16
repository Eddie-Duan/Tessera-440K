p='results/_v24_verify_board.py'
s=open(p,encoding='utf-8').read()
s=s.replace(r"r'TOKENS (\S+) ctrl=(\d+) done=(\d+) n=(\d+) : ([0-9 ]+)'", r"r'TOKENS (\S+) ctrl=(\d+)(?: done=(\d+))? n=(\d+) : ([0-9 ]+)'")
open(p,'w',encoding='utf-8').write(s)
