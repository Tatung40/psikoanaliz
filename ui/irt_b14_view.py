"""B14 polytomous pilot: ordinal GRM/PCM/GPCM/RSM or nominal NRM.

No scoring key is inferred from raw nominal responses. Results from
Python mirt are reported as experimental, never mixed with native B13.
"""
import io
from ui.p_display import truncation_note
from ui.result_panels import titled
import pandas as pd
import streamlit as st
from core.irt_b14 import MODELS,ORDINAL,prepare_polytomous,fit_b14
from reports.irt_b14_narrative import guided_report
from reports.irt_b14_audit import interpretation_audit
from core.irt_b14_profiles import empirical_profiles
from core.irt_b14_model_curves import fitted_category_curves
from core.irt_b14_diagnostics import model_diagnostics
from reports.irt_b14_report import report_tables,export_xlsx,export_zip,category_frequencies,quality_report,safe_frame

def render(data,existing_item_cols=(),id_col=None,group_col=None):
    st.subheader("B14 — Çok Kategorili MTK")
    st.caption("Sıralı kategoriler: GRM, PCM, GPCM, RSM | Sırasız A–E seçenekleri: NRM. "
               "Doğrulama: GRM/PCM/GPCM/NRM R mirt 1.48 ile sayısal uyum (tek veri seti; validation/r_mirt_polytomous) "
               "ve Monte Carlo geri kazanımı (validation/POLYTOMOUS_MC_VALIDATION.md); genel sertifika değildir.")
    model=st.radio("Model",MODELS,horizontal=True,key="b14_model")
    available=[c for c in data.columns if c not in (id_col,group_col)]
    default=[c for c in existing_item_cols if c in available]
    cols=st.multiselect("Madde sütunları",available,default=default or available[:min(10,len(available))],key="b14_items")
    if model=="NRM":
        labels=st.text_input("Nominal seçenekler (virgülle)",value="A,B,C,D,E",key="b14_categories")
        categories=tuple(v.strip().upper() for v in labels.split(","))
        st.info("NRM doğru cevabı zorunlu kılmaz: A–E seçeneklerinin her biri ayrı kategoridir. "
                "Doğru anahtarına göre 0/1 yapmak istiyorsanız B13 ikili MTK kullanın.")
    else:
        categories=None
        st.info("GRM/PCM/GPCM/RSM için 0,1,2,3… gibi sıralı kısmi puanlar gerekli. "
                "A–E seçenek etiketleri bu modellerde başarı düzeyi olarak varsayılmaz.")
    result=None
    if not cols or len(cols)<3:
        st.warning("En az üç madde seçin.")
    else:
        subset=data.loc[:,cols]
        try:
            numeric,category_labels=prepare_polytomous(subset,model,categories=categories)
            st.success(f"Veri uygunluğu: {len(numeric)} kişi, {numeric.shape[1]} madde, "
                       f"{len(category_labels)} kategori.")
            counts=numeric.stack().value_counts().sort_index().rename_axis("Kategori kodu").reset_index(name="Frekans")
            counts["Etiket"]=counts["Kategori kodu"].map(dict(enumerate(category_labels)))
            st.dataframe(titled(counts, "Kategori frekansları"),hide_index=True,use_container_width=True)
            st.dataframe(titled(category_frequencies(numeric,category_labels), "Madde × kategori frekansları"),hide_index=True,use_container_width=True)
            st.markdown("**Gözlenen kategori profilleri (betimsel)**")
            st.caption("Bunlar MTK modeliyle kestirilmiş kategori tepki eğrileri değildir. "
                       "Sıralı modellerde diğer maddelerin toplamına göre oluşan grupları; "
                       "NRM'de ise seçeneklerin ham tercih oranlarını gösterir.")
            profile=empirical_profiles(numeric,category_labels,model)
            if not profile.empty:
                selected_item=st.selectbox("Grafiği çizilecek madde",list(numeric.columns),key="b14_empirical_item")
                part=profile.loc[profile["Madde"]==str(selected_item)]
                if model=="NRM":
                    st.bar_chart(part.set_index("Kategori")["Oran"],y_label="Seçim oranı")
                else:
                    pivot=part.pivot(index="Grup",columns="Kategori",values="Oran")
                    st.line_chart(pivot,y_label="Gözlenen kategori oranı",x_label="Diğer maddelerin ortalama toplam puanı")
                st.download_button("Betimsel kategori profillerini CSV indir",
                    profile.to_csv(index=False).encode("utf-8-sig"),
                    "B14_betimsel_kategori_profilleri.csv",mime="text/csv",key="b14_empirical_csv")
            quality=quality_report(numeric,category_labels,model)
            st.dataframe(titled(quality, "Kategori seyrekliği ve kalite denetimleri"),hide_index=True,use_container_width=True)
            if (quality["Uyarı"]!="—").any():
                st.warning("Bazı maddelerde kategoriler seyrek (<5). Parametre tahminleri kararsız olabilir.")
        except ValueError as e:
            numeric=None
            st.error(f"Veri denetimi: {e}")
        if model=="RSM":
            # The technical reason goes to the generated notes. The visible warning gives the route.
            st.caption("RSM, Python mirt fit_mirt API'sinde bulunmadığı için bu pilot sayfada kestirilmez.")
            st.warning("RSM bu sayfada kullanılamıyor. Derecelendirme Ölçeği Modeli (RSM) sayfasını seçin.")
        if st.button("Python mirt ile B14 pilot analizi",key="b14_run",type="primary",disabled=numeric is None or model=="RSM"):
            try:
                with st.spinner("Çok kategorili model kalibre ediliyor"):
                    result=fit_b14(subset,model,categories=categories)
                import secrets
                st.session_state["b14_current"]={"model":model,"columns":tuple(cols),
                    "datahash":int(pd.util.hash_pandas_object(subset,index=True).sum()),
                    "result":result,"token":secrets.token_hex(8)}
            except Exception as e:
                st.error(f"Kestirim başarısız: {e}")
        saved=st.session_state.get("b14_current")
        if saved and saved["model"]==model and saved["columns"]==tuple(cols) and saved["datahash"]==int(pd.util.hash_pandas_object(subset,index=True).sum()):
            result=saved["result"]
    if result is not None:
        # Optional results (diagnostics, comparison, ZIP) belong to exactly this fit; a refit or data change drops them.
        token=saved["token"] if saved and saved.get("result") is result else None
        st.info(result["status"])
        fit=result["result"]
        st.write(model,"| N:",result["N"],"| Madde:",result["k"])
        try:
            from core.irt_python_mirt_parameters import coef_with_se_table
            summary=coef_with_se_table(fit)
            st.dataframe(titled(summary, "Madde Parametreleri"),hide_index=False,use_container_width=True)
            st.caption("Sabit/tanımlama kısıtlı parametrelerin (ör. PCM a = 1, NRM ilk kategori) SH'si kestirilmediği için boş gösterilir.")
            st.download_button("Madde parametrelerini CSV indir",safe_frame(summary.reset_index()).to_csv(index=False).encode("utf-8-sig"),
                               "B14_pilot_parametreler.csv",mime="text/csv",key="b14_csv",on_click="ignore")
        except Exception as exc:
            st.info(f"Standartlaştırılmış parametre tablosu alınamadı: {exc}")
        st.markdown("### Model ve Madde Uyum Tanıları (Deneysel)")
        if st.button("Model sonrası tanıları çalıştır",key="b14_diagnostics_run"):
            status,tables=model_diagnostics(result)
            st.session_state["b14_diagnostics"]={"token":token,"status":status,"tables":tables}
        diagnostic=st.session_state.get("b14_diagnostics")
        if diagnostic and diagnostic.get("token")==token:
            st.dataframe(diagnostic["status"],hide_index=True,use_container_width=True)
            for diagnostic_name,diagnostic_table in diagnostic["tables"].items():
                st.dataframe(titled(diagnostic_table, diagnostic_name),hide_index=True,use_container_width=True)
                st.download_button(diagnostic_name+" CSV indir",
                    safe_frame(diagnostic_table).to_csv(index=False).encode("utf-8-sig"),
                    "B14_"+diagnostic_name.replace(" ","_")+".csv",
                    mime="text/csv",key="b14_diag_"+diagnostic_name)
            st.caption("Motor çıktılarının varlığı tek başına bilimsel geçerliği kanıtlamaz; "
                       "model, veri ve bağımsız referans incelemesi gerekir.")
        audit=interpretation_audit(result)
        st.markdown("### Model Tabanlı Kategori Tepki Eğrileri (CRC)")
        try:
            curve_table=fitted_category_curves(result)
            curve_items=list(result["items"])
            curve_selected=st.selectbox("CRC maddesi",curve_items,key="b14_crc_item")
            shown_curve=curve_table.loc[curve_table["Madde"]==str(curve_selected)]
            st.line_chart(shown_curve.pivot(index="Theta",columns="Kategori",values="Olasılık"),
                          y_label="Kestirilen yanıt olasılığı",x_label="Theta")
            st.download_button("Model CRC verisi CSV",curve_table.to_csv(index=False).encode("utf-8-sig"),
                               "B14_model_CRC.csv",mime="text/csv",key="b14_crc_csv")
            st.caption("Bu eğriler doğrudan kestirilen modelin olasılık fonksiyonundan hesaplanır; "
                       "modelin bağımsız bilimsel geçerliği ayrıca doğrulanmalıdır.")
        except Exception as exc:
            st.info(f"Model CRC grafiği gösterilemiyor: {exc}. Betimsel profiller kullanılabilir.")
        st.markdown("### Kişi Yetenekleri, Bilgi Fonksiyonları ve Model Karşılaştırması")
        from core.irt_b14_persons_info import person_scores, information_table, model_comparison
        from core.irt_polytomous_methods import supported_methods
        person_method=st.radio("Birey Yetenek Kestirimi",supported_methods(model),key="b14_person_method",horizontal=True)
        persons=None
        try:
            if person_method=="EAP":persons=person_scores(result)
            else:
                from core.reproducible import public_call
                ids=data[id_col].tolist() if id_col in data.columns else None
                persons=public_call("core.irt_polytomous_methods","b14_person_scores",result,method=person_method,identifiers=ids)
            st.dataframe(titled(persons.head(200), "Birey Parametreleri"),hide_index=True,use_container_width=True)
            from ui.irt_person_options import replaced_note
            replaced_note(persons)
            if truncation_note(min(len(persons),200),len(persons)):st.caption(truncation_note(min(len(persons),200),len(persons),export="CSV"))
            if person_method=="EAP":st.caption(f"EAP θ ve posterior SS (Python mirt fscores); {len(persons)} kişi. Kişi kimlikleri eklenmez."
                       + (" NRM'de θ ekseninin işareti kütüphaneye aittir; başarı yönü değildir." if model=="NRM" else ""))
            st.download_button("Kişi yeteneklerini CSV indir",safe_frame(persons).to_csv(index=False).encode("utf-8-sig"),
                               "B14_kisi_yetenekleri.csv",mime="text/csv",key="b14_persons_csv",on_click="ignore")
        except Exception as exc:
            st.info(f"Kişi kestirimi yapılamadı: {exc}")
        try:
            info=information_table(result)
            import plotly.graph_objects as go
            fig=go.Figure()
            fig.add_scatter(x=info["θ"],y=info["Test bilgisi"],name="Test bilgisi")
            fig.add_scatter(x=info["θ"],y=info["SEM(θ)"],name="SEM(θ)",yaxis="y2")
            fig.update_layout(title=f"{model} — Test Bilgi Fonksiyonu ve Koşullu SEM",xaxis_title="θ",
                              yaxis_title="Bilgi",yaxis2=dict(title="SEM",overlaying="y",side="right"),template="plotly_white")
            st.plotly_chart(fig,use_container_width=True)
            st.download_button("Madde/test bilgi fonksiyonlarını CSV indir",info.to_csv(index=False).encode("utf-8-sig"),
                               "B14_bilgi_fonksiyonlari.csv",mime="text/csv",key="b14_info_csv")
        except Exception as exc:
            st.info(f"Bilgi fonksiyonu hesaplanamadı: {exc}")
        if model!="NRM" and st.button("GRM / PCM / GPCM model karşılaştırmasını çalıştır",key="b14_compare_run"):
            with st.spinner("Üç sıralı model kestiriliyor"):
                st.session_state["b14_compare"]=(token,model_comparison(result["coded"]))
        cmp=st.session_state.get("b14_compare")
        if cmp and cmp[0]==token:
            table,lr=cmp[1]
            st.dataframe(table,hide_index=True,use_container_width=True)
            st.download_button("Model karşılaştırmasını CSV indir",
                safe_frame(table.assign(**({"LR (PCM⊂GPCM)":lr["LR"],"sd":lr["sd"],"p":lr["p"]} if lr else {}))).to_csv(index=False).encode("utf-8-sig"),
                "B14_model_karsilastirma.csv",mime="text/csv",key="b14_compare_csv",on_click="ignore")
            if lr:
                st.caption(f"{lr['Karşılaştırma']}: LR = {lr['LR']:.3f}, sd = {lr['sd']}, p = {lr['p']:.4g}. "
                           "GRM ile PCM/GPCM iç içe değildir; yalnızca AIC/BIC karşılaştırılır.")
        st.markdown("### Bilimsel Yorumlama ve Kanıt Denetimi")
        st.write("**Karar:** "+audit["decision"])
        st.dataframe(audit["table"],hide_index=True,use_container_width=True)
        st.download_button("Kanıt denetimini CSV indir",
            audit["table"].to_csv(index=False).encode("utf-8-sig"),
            "B14_bilimsel_denetim.csv",mime="text/csv",key="b14_audit_csv")
        st.markdown("### Akademik Türkçe Açıklamalı Rapor")
        from ui.presentation import results_only
        narrative=results_only(guided_report(result))   # zero-theory: data-specific statements only
        if narrative:st.markdown(narrative)
        st.download_button("Açıklamalı raporu Markdown indir",narrative.encode("utf-8"),
                           "B14_Aciklamali_Rapor.md",mime="text/markdown",key="b14_narrative_dl")
        extras={}
        package_key=token if person_method=="EAP" else (token,person_method)
        if person_method!="EAP" and persons is not None:
            from reports.irt_b14_report import summary_metadata
            extras["Kişi Yetenekleri"]=persons
            extras["Meta"]=pd.concat([summary_metadata(result),pd.DataFrame([{"Özellik":"Birey kestirimi","Değer":person_method}])],ignore_index=True)
        if diagnostic and diagnostic.get("token")==token:
            extras.update({"Tanı Durumu":diagnostic["status"],**{"Tanı - "+k:v for k,v in diagnostic["tables"].items()}})
        if cmp and cmp[0]==token:
            extras["Model Karşılaştırması"]=cmp[1][0]
        tables=report_tables(result,extras)
        st.dataframe(titled(tables["Meta"], "Model ve kestirim bilgileri"),hide_index=True,use_container_width=True)
        left,right=st.columns(2)
        # Downloads must not rerun the page and replace the generated XLSX media URL.
        left.download_button("B14 tüm tablolar Excel",export_xlsx(tables),
            "B14_rapor.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key="b14_xlsx",on_click="ignore")
        if right.button("B14 ZIP paketini hazırla",key="b14_zip_make"):
            st.session_state["b14_zip"]=(package_key,export_zip(result,extras))
        packed=st.session_state.get("b14_zip")
        if packed and packed[0]==package_key:
            right.download_button("B14 ZIP indir",packed[1],
                "B14_rapor.zip",mime="application/zip",key="b14_zip_dl")
        st.caption("Parametre SH, model uyumu ve karşılaştırma yorumları bağımsız doğrulama tamamlanmadan "
                   "kesin bilimsel kanıt olarak sunulmaz.")
