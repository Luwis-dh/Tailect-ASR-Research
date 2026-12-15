"""Retention test factories. Pin exact steps for pilots selected in the development plan."""
import r3_cand4 as c
import r3_status
r3_status.enable(c.sp.m)
def factory(tag,ignored,unused):
 assert tag in {'vcontrol','bcontrol','R03_F0','R03_E2','R03_E3','R03_E4','R03_F1'}
 if tag in {'vcontrol','bcontrol'}:return c.factory(tag)
 return c.factory(tag,'4000' if tag in {'R03_E4','R03_F1'} else '1280')
