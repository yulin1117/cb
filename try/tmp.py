for field_name, topic_ids in topics_by_field.items():
    print(f"\n=======================================================")
    print(f"📂 Field: {field_name} (Target: {target_n_per_field} topics)")
    print(f"=======================================================")

    # 1. 整理該 Field 的候選 URL
    candidate_urls = []
    for tid in topic_ids:
        tid = str(tid).strip()
        if not tid:
            continue
        if tid.startswith("http"):
            candidate_urls.append(tid.rstrip("/"))
        else:
            candidate_urls.append(f"https://openalex.org/{tid}".rstrip("/"))

    if not candidate_urls:
        print(f"⚠️ No topics selected for field {field_name}. Skipping to next field.")
        continue  # 👈 改用 continue 避免直接結束整體程式

    successful_count = 0

    # 2. 遍歷候選 Topics
    for candidate_idx, topic_url in enumerate(candidate_urls, 1):
        topic_id = topic_url.split("/")[-1]
        print(f"\n[{field_name}] Trying Topic ({candidate_idx}/{len(candidate_urls)}): {topic_id} ...")

        # -----------------------------
        # Metadata lookup (避免變數名稱覆蓋)
        # -----------------------------
        meta = topic_meta_by_id.get(topic_url) or topic_meta_by_id.get(topic_id) or {}
        oa_display_name = str(meta.get("display_name", "")).strip() or topic_id

        field_obj = meta.get("field") if isinstance(meta, dict) else None
        oa_field_id = ""
        oa_field_name = ""
        if isinstance(field_obj, dict):
            oa_field_id = str(field_obj.get("id", "")).strip()
            oa_field_name = str(field_obj.get("display_name", "")).strip()

        openalex_topic_str = f"{oa_display_name} ({topic_id})"
        if oa_field_name and oa_field_id:
            field_str = f"{oa_field_name} ({oa_field_id.split('/')[-1]})"
        elif oa_field_name:
            field_str = oa_field_name
        elif oa_field_id:
            field_str = oa_field_id
        else:
            field_str = ""

        # -----------------------------
        # Step 1: 爬取與初步過濾
        # -----------------------------
        try:
            works = get_works_for_topic(topic_url=topic_url, n=2000)
            if not works or len(works) < 50:
                print(f"  [SKIP] Too few valid papers ({len(works) if works else 0} < 50) for {topic_id}. Trying next candidate.")
                continue
        except Exception as e:
            print(f"  [ERROR] Paper fetching failed for {topic_id}: {e}")
            continue

        # -----------------------------
        # Step 2: 分群與選取最佳 Cluster
        # -----------------------------
        current_reps_budget = 50
        try:
            _, _, _, selected_cluster = cluster_topic(
                topic_url=topic_url,
                representative_abstracts=current_reps_budget
            )
        except Exception as e:
            print(f"  [ERROR] Initial clustering failed for {topic_id}: {e}")
            continue

        if selected_cluster == -1:
            print(f"  [SKIP] Failed to form valid clusters for {topic_id}. Trying next candidate.")
            continue

        # -----------------------------
        # Step 4: Incremental LLM Gate Filter Loop
        # -----------------------------
        final_verified_papers = []
        loop_round = 1
        max_resample_attempts = 10

        while loop_round <= max_resample_attempts:
            print(f"🔄 Pipeline round {loop_round} | Budget: top {current_reps_budget} works in Cluster {selected_cluster}...")
            
            try:
                gold_passed_count, verified_papers = run_llm_final_check(
                    topic_url=topic_url,
                    selected_cluster=selected_cluster,
                    representative_abstracts=current_reps_budget
                )
            except Exception as check_err:
                print(f"  [ERROR] LLM Final Gate crashed: {check_err}")
                gold_passed_count = 0
                verified_papers = []
            
            print(f"   📊 Final Gate Audit Result: {gold_passed_count} papers PASSED semantic verification.")
            
            if gold_passed_count >= 20:
                print(f"   🟢 [SUCCESS] Gate passed! Topic {topic_id} secured {gold_passed_count} gold works.")
                final_verified_papers = verified_papers[:20]
                break
            else:
                print(f"   ⚠️ [GATE BLOCKED] Only {gold_passed_count} clean works found < 20.")

            current_reps_budget += 20
            loop_round += 1
            if loop_round <= max_resample_attempts:
                print(f"🚀 [SCALING POOL] Expanding search budget to top{current_reps_budget} for the next round...")

        # -----------------------------
        # Step 5: TopicGPT Labeling & 存檔
        # -----------------------------
        if not final_verified_papers:
            print(f"❌ [FAILED] Topic {topic_id} could not reach 20 verified papers after {max_resample_attempts} rounds. Skipping candidate.")
            continue  # 👈 驗證失敗直接跳下一個 candidate，不寫入 rows

        print(f"🏷️ [TopicGPT] Generating topic name & description using {len(final_verified_papers)} clean papers...")
        try:
            selected_payload = run_topic_gpt_on_verified_papers(
                topic_url=topic_url,
                verified_papers=final_verified_papers
            )
        except Exception as gpt_err:
            print(f"  [WARNING] TopicGPT labeling failed for {topic_id}: {gpt_err}")
            selected_payload = {
                "topic_name": f"Topic_{topic_id}_Cluster_{selected_cluster}",
                "description": "Topic description generation failed."
            }

        final_save_path = os.path.join("../out", "topics", topic_id, "final_verified_papers.json")
        try:
            with open(final_save_path, "w", encoding="utf-8") as f:
                json.dump({
                    "topic_id": topic_id,
                    "selected_cluster": selected_cluster,
                    "topic_name": selected_payload.get("topic_name", ""),
                    "description": selected_payload.get("description", ""),
                    "total_verified": len(final_verified_papers),
                    "budget_used": current_reps_budget,
                    "papers": final_verified_papers
                }, f, ensure_ascii=False, indent=2)
            print(f"   💾 Successfully stored {len(final_verified_papers)} clean papers to: {final_save_path}")
            
            successful_count += 1
            print(f"  ✅ [SUCCESS] Topic {topic_id} completed! ({successful_count}/{target_n_per_field} for {field_name})")
        except Exception as save_err:
            print(f"   [ERROR] Failed to save gold verified papers for {topic_id}: {save_err}")
            continue

        # -----------------------------
        # Step 6: 僅在成功存檔後記錄至 CSV Summary
        # -----------------------------
        ours_topic = str(selected_payload.get("topic_name", "")).strip()
        ours_desc = str(selected_payload.get("description", "")).strip()

        if not ours_topic:
            ours_topic = f"Topic_{topic_id}_Cluster_{selected_cluster}"

        rows.append({
            "Topic": ours_topic,
            "Description": ours_desc,
            "OpenAlex-Topic": openalex_topic_str,
            "Field": field_str,
        })

        print(f"  Completed topic {topic_id} -> Cluster {selected_cluster}: {ours_topic}")

        # -----------------------------
        # Step 7: 檢查是否達成目標配額
        # -----------------------------
        if successful_count >= target_n_per_field:
            print(f"\n🎉 Target of {target_n_per_field} topics reached for field: {field_name}!")
            break

    if successful_count < target_n_per_field:
        print(f"\n⚠️ [WARNING] Field '{field_name}' only achieved {successful_count}/{target_n_per_field} successful topics (candidate pool exhausted).")