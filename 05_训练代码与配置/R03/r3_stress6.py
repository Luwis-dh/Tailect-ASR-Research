"""Retention test factories. Pin exact steps for pilots selected in the development plan."""
import r3_cand5 as c
import r3_status
r3_status.enable(c.sp.m)
def factory(tag,ignored,unused):
 assert tag in {'vcontrol','bcontrol','R03_F0','R03_E2','R03_E3','R03_E4','R03_F1','R03_EC0','R03_EC1','R03_E5','R03_F2'}
 if tag in {'vcontrol','bcontrol'}:return c.factory(tag)
 return c.factory(tag,'4000' if tag in {'R03_E4','R03_F1','R03_E5'} else '512' if tag in {'R03_EC0','R03_EC1'} else '1280')
