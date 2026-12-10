                                        ensure_ascii=False, default=str
                                    )[:1600],
                                    "exit_code": result.get("exit_code") if isinstance(result, dict) else None,
                                    "timed_out": result.get("timed_out") if isinstance(result, dict) else None,
                                })
                                evidence[step_id_at_tool_start] = receipts[-20:]

                            tool_ok = _tool_result_is_successful(result)
                            tool_payload = {"ok": tool_ok, "result": result}
                            content = json.dumps(tool_payload, ensure_ascii=False)

                        tool_result_ok = False
                        tool_failure_info = None
                        # Initialize both values for successful receipts and malformed
                        # payloads; the success path must not inherit an unbound local.
                        legacy_tool_ok = False
                        legacy_failure_info = None
                        try:
                            parsed_tool_content = json.loads(content)
                            legacy_tool_ok = (
                                isinstance(parsed_tool_content, dict)
                                and parsed_tool_content.get("ok") is True
                            )
                            if not legacy_tool_ok and not controller_blocked:
                                failure_blob = (
                                    parsed_tool_content.get("error")
                                    or parsed_tool_content.get("result")
                                    or content
                                ) if isinstance(parsed_tool_content, dict) else content
                                if isinstance(failure_blob, dict):
                                    failure_blob = (
                                        failure_blob.get("error")
                                        or json.dumps(failure_blob, ensure_ascii=False, default=str)
                                    )
                                legacy_failure_info = classify_failure(
                                    name, args, str(failure_blob)
                                )
                        except (TypeError, json.JSONDecodeError):
                            legacy_failure_info = classify_failure(name, args, content)

                        # Count every unsuccessful dispatch exactly once, regardless
                        # of whether it returned an error payload or raised an exception.
                        if step_id_at_tool_start is not None and not controller_blocked:
                            if legacy_tool_ok:
                                step_tool_failures[step_id_at_tool_start] = 0
                            else:
                                step_tool_failures[step_id_at_tool_start] = (